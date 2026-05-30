import tensorflow as tf
import numpy as np
from typing import Tuple

class Transformation_matrix_trainer(tf.keras.Model):
    def __init__(self,
                 total_dims,          
                 n_PCs,               
                 l1_regularization=0.02,
                 l2_regularization=0.02):
        super().__init__()
        assert n_PCs <= total_dims, "n_PCs must be <= total_dims"

        self.total_dims = total_dims    
        self.n_PCs = n_PCs              

        self._input_shape = (3, total_dims + 1)

        self.l1_regularization = l1_regularization
        self.l2_regularization = l2_regularization
        self.built = False

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(self.n_PCs, self.n_PCs),
            initializer=tf.keras.initializers.Constant(
                np.random.uniform(0.8, 1.2, (self.n_PCs, self.n_PCs))
            ),
            trainable=True,
            regularizer=tf.keras.regularizers.L1L2(
                l1=self.l1_regularization,
                l2=self.l2_regularization
            ),
            name="W_head"
        )

        if self.total_dims > self.n_PCs:
            tail_dim = self.total_dims - self.n_PCs
            self.tail_scale = self.add_weight(
                shape=(tail_dim,), 
                initializer=tf.keras.initializers.Constant(1.0),
                trainable=True,
                regularizer=tf.keras.regularizers.L1L2(
                    l1=self.l1_regularization,
                    l2=self.l2_regularization
                ),
                name="tail_scale"
            )
        else:
            self.tail_scale = None

        self.built = True

    def call(self, inputs, training=True):
        target = self.transform_face(inputs[:, 0, :self.total_dims])
        similar = self.transform_face(inputs[:, 1, :self.total_dims])
        dissimilar = self.transform_face(inputs[:, 2, :self.total_dims])

        sims = self.compute_similarities(
            target, similar, dissimilar,
            method="others",
            distance_metric='euclidean'
        )

        scores = tf.expand_dims(tf.abs(inputs[:, 1, -1] - inputs[:, 2, -1]), axis=-1)

        sims2 = tf.expand_dims(sims[0], axis=-1) - tf.expand_dims(sims[1], axis=-1)
        output = tf.nn.sigmoid(scores * sims2)

        return output

    def transform_face(self, X):
        x_head = X[:, :self.n_PCs]             
        y_head = tf.matmul(x_head, self.W)     

        if self.tail_scale is not None:
            x_tail = X[:, self.n_PCs:]         
            y_tail = x_tail * self.tail_scale  
            return tf.concat([y_head, y_tail], axis=1)
        else:
            return y_head

    def compute_similarities(self, anchor: tf.Tensor, positive: tf.Tensor,
                             negative: tf.Tensor, method: str,
                             distance_metric: str = 'euclidean') -> Tuple:
        if distance_metric == 'dot':
            pos_sim = tf.reduce_sum(anchor * positive, axis=1)
            neg_sim = tf.reduce_sum(anchor * negative, axis=1)
            if method == 'odd_one_out':
                neg_sim_2 = tf.reduce_sum(positive * negative, axis=1)
                return pos_sim, neg_sim, neg_sim_2
            else:
                return pos_sim, neg_sim

        elif distance_metric == 'euclidean':
            pos_sim = tf.sqrt(tf.reduce_sum(tf.square(anchor - positive), axis=1))
            neg_sim = tf.sqrt(tf.reduce_sum(tf.square(anchor - negative), axis=1))
            if method == 'odd_one_out':
                neg_sim_2 = tf.sqrt(tf.reduce_sum(tf.square(positive - negative), axis=1))
                return pos_sim, neg_sim, neg_sim_2
            else:
                return pos_sim, neg_sim

        elif distance_metric == 'cosine':
            def cosine_similarity(a, b):
                dot_product = tf.reduce_sum(tf.multiply(a, b), axis=1)
                norm_a = tf.sqrt(tf.reduce_sum(tf.square(a), axis=1))
                norm_b = tf.sqrt(tf.reduce_sum(tf.square(b), axis=1))
                return tf.sqrt(2 - (2 * dot_product / (norm_a * norm_b)))

            pos_sim = cosine_similarity(anchor, positive)
            neg_sim = cosine_similarity(anchor, negative)
            if method == 'odd_one_out':
                neg_sim_2 = cosine_similarity(positive, negative)
                return pos_sim, neg_sim, neg_sim_2
            else:
                return pos_sim, neg_sim

    def reinitialize_weights(self):
        self.W.assign(
            tf.keras.initializers.Constant(
                np.random.uniform(0.8, 1.2, (self.n_PCs, self.n_PCs))
            )(shape=self.W.shape)
        )
        if self.tail_scale is not None:
            # Reset all tail scales to 1.0
            self.tail_scale.assign(tf.ones_like(self.tail_scale))

    def get_full_matrix(self):
        W_head_np = self.W.numpy()
        if self.tail_scale is None:
            return W_head_np

        tail_dim = self.total_dims - self.n_PCs

        tail_block = np.diag(self.tail_scale.numpy())

        top = np.concatenate(
            [W_head_np, np.zeros((self.n_PCs, tail_dim))],
            axis=1
        )
        bottom = np.concatenate(
            [np.zeros((tail_dim, self.n_PCs)), tail_block],
            axis=1
        )
        return np.concatenate([top, bottom], axis=0)