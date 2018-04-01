## 1주차(2018.03.24) ##
'모두를 위한 딥러닝' 7~11강 학습  
### CNN(Convolutional Neural Network) ###

### CIFAR-10 Image Classification using CNN ###
training data 
```python
from tensorflow.python.keras._impl.keras.datasets.cifar10 import load_data

label_name = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

(x_train, y_train), (x_test, y_test) = load_data()
y_one_hot_train = tf.squeeze(tf.one_hot(y_train, 10), 1)
y_one_hot_test = tf.squeeze(tf.one_hot(y_test, 10), 1)
```
batch
```python
batch_size = 100

total_batch = int(len(x_train) / batch_size)
for batch_x, batch_y in zip(np.split(x_train, batch_size), np.split(y_one_hot_train, batch_size)):
    #using batch_x, batch_y
```
<img src="https://github.com/SRF-2018/DeepLearning/tree/master/public/images/cifar_image_classification_cnn.png" width="100%">