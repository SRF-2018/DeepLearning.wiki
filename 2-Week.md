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

```python
for i in random.sample(range(1, int(len(x_test))), 10):
    plt.imshow(x_test[i])
    predict_label = sess.run(tf.arg_max(hypothesis, 1),
                         feed_dict={X: np.expand_dims(x_test[i], 0), Y: np.expand_dims(y_one_hot_test[i], 0),
                                   keep_prob: 1})
    textstr = 'predicted : ' + label_name[int(predict_label)] + ", label : " + label_name[y_test[i][0]]
    plt.text(1, 40, textstr, fontsize=14)
    plt.subplots_adjust(bottom=0.25)
    plt.show()
```
batch  
```python
batch_size = 100

total_batch = int(len(x_train) / batch_size)
for batch_x, batch_y in zip(np.split(x_train, batch_size), np.split(y_one_hot_train, batch_size)):
    #using batch_x, batch_y
```
<img src="https://github.com/SRF-2018/DeepLearning/blob/master/public/images/cifar_image_classification_cnn.png">
results  
<img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_1.png" width="20%"><img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_2.png" width="20%"><img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_3.png" width="20%"><img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_4.png" width="20%"><img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_5.png" width="20%"><img 
<img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_6.png" width="20%"><img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_7.png" width="20%"><img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_8.png" width="20%"><img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_9.png" width="20%"><img src="https://github.com/SRF-2018/DeepLearning/blob/master/bgh2982/Images/cifar_10.png" width="20%">