import tensorflow as tf
import numpy as np
from typing import Tuple



class Face_space_constructor_model(tf.keras.Model):
    def __init__(self, input_shape=(3), N_dims = 100, N_image = 2275, metric = "euclidean", l1_regularization=0.001, l2_regularization=0.001):
        super().__init__()
        self._input_shape = input_shape
        self.built = False
        self.N_dims = N_dims    # specifies number of dims representing each image
        self.N_image = N_image  # specifies number of images used in dataset
        self.metric = metric  
        self.l1_regularization = l1_regularization
        self.l2_regularization = l2_regularization

    def build(self, input_shape):
        self.W = self.add_weight(shape=(self.N_image,self.N_dims),
                                     initializer=tf.keras.initializers.Constant(np.random.uniform(-2, 2,(self.N_image, self.N_dims))),
                                     regularizer=tf.keras.regularizers.L1L2(l1=self.l1_regularization, l2=self.l2_regularization),
                                     trainable=True)
        self.built = True

    def call(self, inputs, training=True):
        idx = tf.cast(inputs[:, :3], tf.int32)
        target     = tf.gather(self.W, idx[:, 0])
        choice1    = tf.gather(self.W, idx[:, 1])
        choice2    = tf.gather(self.W, idx[:, 2])
        sims = self.compute_similarities(target, choice1, choice2, distance_metric=self.metric)
        sims= tf.expand_dims(sims[0],axis=-1) - tf.expand_dims(sims[1],axis=-1)
        
        scores=tf.abs(inputs[:,4]-inputs[:,3])
        scores2 = tf.expand_dims(scores,axis=-1)
        output = tf.nn.sigmoid((scores2 * sims)/0.2)

        return output
    
    def compute_similarities(self, anchor: tf.Tensor, positive: tf.Tensor, negative: tf.Tensor,
                             distance_metric: str = 'euclidean') -> Tuple:
        if distance_metric == 'dot':
            ch1_sim = tf.reduce_sum(anchor * choice1, axis=1)
            ch2_sim = tf.reduce_sum(anchor * choice2, axis=1)
            return ch1_sim, ch2_sim
        elif distance_metric == 'euclidean':
            ch1_sim = tf.sqrt(tf.reduce_sum(tf.square(anchor - choice1), axis=1))
            ch2_sim = tf.sqrt(tf.reduce_sum(tf.square(anchor - choice2), axis=1))
            return ch1_sim, ch2_sim
        elif distance_metric == 'cosine':
            def cosine_similarity(a, b):
                dot_product = tf.reduce_sum(tf.multiply(a, b), axis=1)
                norm_a = tf.sqrt(tf.reduce_sum(tf.square(a), axis=1))
                norm_b = tf.sqrt(tf.reduce_sum(tf.square(b), axis=1))
                cos_similarity = dot_product / (norm_a * norm_b)
                return 1-cos_similarity

            ch1_sim = cosine_similarity(anchor, choice1)
            ch2_sim = cosine_similarity(anchor, choice2)
            return pos_sim, neg_sim
    def reinitialize_weights(self):
        self.W.assign(tf.keras.initializers.Constant(np.random.uniform(-2, 2, (self.N_image, self.N_dims)))(shape=self.W.shape))