这个mnist用例演示了使用Tflite-micro的基本流程，包括了训练模型，模型转换及量化，部署到Nuclei Core的流程。

## 1 模型训练

**step1：使用keras训练模型并保存为h5格式**

~~~python
# mnist_train.py
import tensorflow as tf
from tensorflow import keras

print("TensorFlow version {}".format(tf.__version__))

(train_images, train_labels),(test_images, test_labels) = tf.keras.datasets.mnist.load_data()
class_num = 10

# Train the model
model = tf.keras.models.Sequential([
    keras.layers.Flatten(input_shape=(train_images.shape[1], train_images.shape[2])),  # input_shape=(28,28)
    keras.layers.Dense(512, activation=tf.nn.relu),
    keras.layers.Dense(64, activation=tf.nn.relu),
    keras.layers.Dense(class_num, activation=tf.nn.softmax)
])
model.compile(optimizer='Adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("model stucture:")
model.summary()

# train
model.fit(train_images, train_labels, epochs=5, batch_size=64)

# evaluate accuracy
loss, acc = model.evaluate(test_images, test_labels)
print("Restored model, accuracy: {:5.2f}% loss: {}".format(100*acc, loss))

# Convert the model to tflite
model.save('mnist_train.h5')
del model
~~~

日志如下：

~~~log
TensorFlow version 2.12.0
model stucture:
Model: "sequential"
_________________________________________________________________
 Layer (type)                Output Shape              Param #
=================================================================
 flatten (Flatten)           (None, 784)               0

 dense (Dense)               (None, 512)               401920

 dense_1 (Dense)             (None, 64)                32832

 dense_2 (Dense)             (None, 10)                650

=================================================================
Total params: 435,402
Trainable params: 435,402
Non-trainable params: 0
_________________________________________________________________
Epoch 1/5
938/938 [==============================] - 3s 3ms/step - loss: 1.4964 - accuracy: 0.7708
Epoch 2/5
938/938 [==============================] - 3s 3ms/step - loss: 0.5160 - accuracy: 0.8773
Epoch 3/5
938/938 [==============================] - 3s 3ms/step - loss: 0.2994 - accuracy: 0.9254
Epoch 4/5
938/938 [==============================] - 3s 3ms/step - loss: 0.1852 - accuracy: 0.9519
Epoch 5/5
938/938 [==============================] - 3s 3ms/step - loss: 0.1400 - accuracy: 0.9615
313/313 [==============================] - 1s 2ms/step - loss: 0.1657 - accuracy: 0.9590
Restored model, accuracy: 95.90% loss:  0.17
~~~

最终获得mnist_train.h5，准确率为95.90%。

**step2：模型量化**

选择全整形量化。

~~~python
# mnist_quant_full_integer.py
import tensorflow as tf
from tensorflow import keras
import numpy as np
print("TensorFlow version {}".format(tf.__version__))

# load h5模型，并评估其精度
(train_images, train_labels),(test_images, test_labels) = tf.keras.datasets.mnist.load_data()
model = keras.models.load_model('mnist_train.h5')  # 创建 HDF5 文件 'mnist_train.h5'
# evaluate accuracy
loss, acc = model.evaluate(test_images, test_labels)
print("Restored model, accuracy: {:5.2f}% loss: {:5.2f}".format(100*acc, loss))

tflite_mnist_model = 'mnist_quant_full_integer.tflite'
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

def representative_data_gen():
    for image in train_images[0:100,:,:]:
        yield[image.reshape(-1,train_images.shape[1],train_images.shape[2]).astype("float32")]
# 设置representative_dataset
converter.representative_dataset = representative_data_gen
# 设置ops量化类型
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
# 设置模型输入输出数据格式
converter.inference_input_type = tf.uint8 # or tf.uint8
converter.inference_output_type = tf.uint8 # or tf.uint8

tflite_model = converter.convert()
flatbuffer_size = open(tflite_mnist_model, "wb").write(tflite_model)

print('full_integer: The size of the converted flatbuffer is: %d bytes' % flatbuffer_size)
~~~

## 2 检测模型

**step1：查看量化后的模型**

通过https://netron.app/ 查看


**step2：评估量化后模型的准确率**

~~~python
# check_tflite.py
import tensorflow as tf
from tensorflow import keras
import numpy as np
print("TensorFlow version {}".format(tf.__version__))

(train_images, train_labels),(test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# 评估量化后模型的准确度
#在PC python中测试tf lite 模型的准确率
def evaluate(interpreter_path):
    #加载模型并分配张量
    interpreter = tf.lite.Interpreter(model_path=interpreter_path)
    interpreter.allocate_tensors()

    #获得输入输出张量.
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    import numpy as np
    index = input_details[0]['index']
    shape = input_details[0]['shape']
    acc_count = 0
    image_count = test_images.shape[0]
    for i in range(image_count):
        interpreter.set_tensor(index, test_images[i].reshape(shape).astype("uint8"))
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        label = np.argmax(output_data)
        if label == test_labels[i]:
            acc_count += 1
    print("test_images accuracy is {:.2%}".format(acc_count/(image_count)))

tflite_mnist_model = 'mnist_quant_full_integer.tflite'
evaluate(tflite_mnist_model)
~~~

测试结果如下：

~~~log
TensorFlow version 2.12.0
test_images accuracy is 95.69%
~~~

## 3 部署

**step1：将mnist模型序列化**

使用linux的xxd工具可以将模型转化为16进制数组。

~~~shell
xxd -i mnist_quant_full_integer.tflite > mnist_quant_full_integer.cc
~~~

得到了模型的16进制数组，如下：

~~~c
unsigned char mnist_quant_full_integer_tflite[] = {
  0x20, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33, 0x00, 0x00, 0x00, 0x00,
  0x14, 0x00, 0x20, 0x00, 0x1c, 0x00, 0x18, 0x00, 0x14, 0x00, 0x10, 0x00,
  0x0c, 0x00, 0x00, 0x00, 0x08, 0x00, 0x04, 0x00, 0x14, 0x00, 0x00, 0x00,
  0x1c, 0x00, 0x00, 0x00, 0x88, 0x00, 0x00, 0x00, 0xe0, 0x00, 0x00, 0x00,
  0xd0, 0xad, 0x06, 0x00, 0xe0, 0xad, 0x06, 0x00, 0x1c, 0xb7, 0x06, 0x00,
  0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
  0xc6, 0x50, 0xf9, 0xff, 0x0c, 0x00, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x00,
  0x38, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x73, 0x65, 0x72, 0x76,
  ...
}
unsigned int mnist_quant_full_integer_tflite_len = 440248;
~~~

**step2：搭建tflm工程**

有两种方式：命令行和IDE，可以参照[README.md](https://github.com/Nuclei-Software/npk-tflm/blob/main/README.md)

这里以Ubuntu下命令行的方式为例，简单的记录一下搭建过程，详细可以参照上述README.md（IDE方式可以新建一个已有的example，然后全部替换成mnist即可）。

1. 下载Nuclei SDK (v0.4.1)

   ~~~sh
   git clone -b '0.4.1' https://github.com/Nuclei-Software/nuclei-sdk.git
   ~~~

2. 下载**tflm** zip包

   ~~~sh
   git clone https://github.com/Nuclei-Software/npk-tflm.git
   ~~~

3. 将tflm包放到对应位置

   ~~~sh
   nuclei-sdk$ tree -L 2
   .
   ├── application
   │   ├── baremetal
   │   ├── freertos
   │   ├── rtthread
   │   └── ucosii
   ├── Build
   │   ├── gmsl
   │   ├── Makefile.base
   │   ├── Makefile.components
   │   ├── Makefile.conf
   │   ├── Makefile.core
   │   ├── Makefile.files
   │   ├── Makefile.misc
   │   ├── Makefile.rtos
   │   ├── Makefile.rules
   │   └── Makefile.soc
   ├── Components                   # Put tflm here
   │   └── tflm                     # Make sure structure like this tflm/examples
   ├── doc
   │   ├── Makefile
   │   ├── requirements.txt
   │   └── source
   ├── LICENSE
   ├── Makefile
   ├── NMSIS
   │   ├── build.mk
   │   ├── Core
   │   ├── DSP
   │   ├── Library
   │   ├── NN
   │   └── npk.yml
   ├── NMSIS_VERSION
   ├── npk.yml
   ....
   ~~~

4. 下载工具链并设置路径，参考https://doc.nucleisys.com/nuclei_sdk/quickstart.html 中《Install and Setup Tools in Linux》的环境配置

5. 编译运行用例

   tflm examples中官方提供了3个用例：hello_world、micro_speech、person_detection

   ~~~sh
   # 以helloworld为例
   $ cd nuclei-sdk/Components/tflm/examples/hello_world
   $ make SOC=evalsoc CORE=nx900fd clean run_qemu
   ~~~

   qemu上运行结果如下：

   ~~~sh
   Run program hello_world.elf on qemu-system-riscv64
   qemu-system-riscv64 -M nuclei_n,download=ilm -cpu nuclei-nx900fd,ext= -smp 1 -icount shift=0 \
           -nodefaults -nographic -serial stdio -kernel hello_world.elf
   Nuclei SDK Build Time: Jun  5 2023, 16:28:16
   Download Mode: ILM
   CPU Frequency 999999078 Hz
   CPU HartID: 0
   ~~~ALL TESTS PASSED~~~
   ~~~

**step 3：将mnist导入到tflm并测试**

1. 在Components/tflm/examples目录新增mnist用例

   ~~~sh
   $ cd nuclei-sdk/Components/tflm/examples
   $ mkdir mnist
   $ ls
   hello_world  micro_speech  mnist  person_detection
   ~~~

2. 编写源码，代码可见github:

   ~~~sh
   https://github.com/surez-ok/npk-tflm/tree/main/examples/mnist
   ~~~

   几个主要文件如下：

   mnist_test.cc

   ~~~c
   /* Copyright 2023 The TensorFlow Authors. All Rights Reserved.
   
   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at
   
       http://www.apache.org/licenses/LICENSE-2.0
   
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
   ==============================================================================*/
   
   #include <math.h>
   
   #include "tensorflow/lite/core/c/common.h"
   #include "tensorflow/lite/micro/micro_interpreter.h"
   #include "tensorflow/lite/micro/micro_log.h"
   #include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
   #include "tensorflow/lite/micro/system_setup.h"
   #include "tensorflow/lite/schema/schema_generated.h"
   #include "mnist_int8_model_data.h"
   #include "image_provider.h"
   
   namespace {
     const tflite::Model* model = nullptr;
     tflite::MicroInterpreter* interpreter = nullptr;
     TfLiteTensor* input = nullptr;
     // An area of memory to use for input, output, and intermediate arrays.
     constexpr int kTensorArenaSize = 5 * 1024;
     static uint8_t tensor_arena[kTensorArenaSize];
   }  // namespace
   
   // The name of this function is important for Arduino compatibility.
   void setup() {
     tflite::InitializeTarget();
     // Map the model into a usable data structure. This doesn't involve any
     // copying or parsing, it's a very lightweight operation.
     model = tflite::GetModel(mnist_quant_full_integer_tflite);
     if (model->version() != TFLITE_SCHEMA_VERSION) {
       MicroPrintf(
           "Model provided is schema version %d not equal "
           "to supported version %d.\n",
           model->version(), TFLITE_SCHEMA_VERSION);
     }
   
     static tflite::MicroMutableOpResolver<4>  op_resolver;
     if (op_resolver.AddFullyConnected() != kTfLiteOk) {
       return;
     }
     if (op_resolver.AddSoftmax() != kTfLiteOk) {
       return;
     }
     if (op_resolver.AddReshape() != kTfLiteOk) {
       return;
     }
     if (op_resolver.AddQuantize() != kTfLiteOk) {
       return;
     }
   
     // Build an interpreter to run the model with.
     static tflite::MicroInterpreter static_interpreter(
         model, op_resolver, tensor_arena, kTensorArenaSize);
     interpreter = &static_interpreter;
   
     // Allocate memory from the tensor_arena for the model's tensors.
     TfLiteStatus allocate_status = interpreter->AllocateTensors();
     if (allocate_status != kTfLiteOk) {
       MicroPrintf("AllocateTensors() failed");
       return;
     }
   
     // Obtain a pointer to the model's input tensor
     input = interpreter->input(0);
   
     // Make sure the input has the properties we expect
     if (input == nullptr) {
       MicroPrintf("Input tensor is null.");
       return;
     }
   }
   
   int main(int argc, char* argv[]) {
     setup();
    
     // Get image from provider.
     if (kTfLiteOk != GetImage(28, 28, 1, input->data.int8)) {
       MicroPrintf("Image capture failed.");
     }
   
     // Run the model on this input and make sure it succeeds.
     if (kTfLiteOk != interpreter->Invoke()) {
       MicroPrintf("Invoke failed.");
     }
   
     TfLiteTensor* output = interpreter->output(0);
   
     // Process the inference results.
     uint8_t max = output->data.uint8[0];
     uint8_t score;
     uint8_t index = 0;
     for (int i = 0; i < 10; i++) {
       score = output->data.uint8[i];
       if (max < score) {
         max = score;
         index = i;
       }
      // printf("%d\r\n", score);
     }
     printf("predict num is %d\r\n", index);
   
     return kTfLiteOk;
   }
   ~~~

   准备测试数据，测试数据是数字5：image_provider.cc

   ~~~c
   #include "image_provider.h"
   
   TfLiteStatus GetImage(int image_width, int image_height, int channels, int8_t* image_data) {
   
   	int image_data_tmp[784] ={
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   3,  18,  18,  18, 126, 136, 175,  26, 166, 255, 247, 127,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,  30,  36,  94, 154, 170, 253, 253, 253, 253, 253, 225, 172, 253, 242, 195,  64,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,  49, 238, 253, 253, 253, 253, 253, 253, 253, 253, 251,  93,  82,  82,  56,  39,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,  18, 219, 253, 253, 253, 253, 253, 198, 182, 247, 241,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,  80, 156, 107, 253, 253, 205,  11,   0,  43, 154,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,  14,   1, 154, 253,  90,   0,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0, 139, 253, 190,   2,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,  11, 190, 253,  70,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,  35, 241, 225, 160, 108,   1,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,  81, 240, 253, 253, 119, 25 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,  45, 186, 253, 253, 150,  27,   0,   0,   0,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,  16,  93, 252, 253, 187,   0,   0,   0,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0, 249, 253, 249,  64,   0,   0,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,  46, 130, 183, 253,253 ,207 ,  2 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,  39, 148, 229, 253, 253, 253, 250, 182,   0,   0,   0,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,  24, 114, 221, 253, 253, 253, 253, 201, 78 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,  23,  66, 213, 253, 253, 253, 253, 198,  81,   2,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 , 18, 171, 219, 253, 253, 253, 253, 195,  80,   9,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 , 55 ,172 ,226, 253, 253, 253, 253, 244, 133,  11,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,136 ,253 ,253, 253, 212, 135, 132,  16,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,
      0 ,  0 ,  0 ,  0 ,  0 ,  0 ,  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0
   
   	};
   
   
   	for (int i = 0; i < image_width * image_height * channels; ++i) {
   	  
   		image_data[i] =	image_data_tmp[i];
   
   
     }
     return kTfLiteOk;
   }
   ~~~

   

3. 编写Makefile

   ~~~c
   TARGET = mnist
   
   NUCLEI_SDK_ROOT = ../../../..
   
   SRCDIRS = . models
   
   INCDIRS = . models
   
   MIDDLEWARE := tflm
   
   NMSIS_LIB := nmsis_nn
   
   COMMON_FLAGS := -O2
   
   include $(NUCLEI_SDK_ROOT)/Build/Makefile.base
   
   ~~~

   

4. 执行（这里运行在qemu上）

   ~~~c
   make SOC=evalsoc CORE=nx900fd run_qemu
   ~~~

   串口输出如下：

   ~~~log
   Nuclei SDK Build Time: Jun  6 2023, 12:56:12
   Download Mode: ILM
   CPU Frequency 1000001372 Hz
   CPU HartID: 0
   predict num is 5
   ~~~

   可见预测成功。