bmu_loc = tf.reshape(tf.slice(self._location_vects, slice_input, 
                        tf.constant(np.array([1, 2]), dtype=tf.int64) ), [2])
