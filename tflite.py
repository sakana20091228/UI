import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path="best_float32.tflite")
interpreter.allocate_tensors()
print("Input:", interpreter.get_input_details()[0]["shape"])
print("Output:", interpreter.get_output_details()[0]["shape"])