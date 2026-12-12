# Deep Learning – Course Notes

## Convolutional neural networks

A convolutional neural network (CNN) is designed for images. Convolutional layers slide small filters over the image to detect local features such as edges and textures. Pooling layers reduce the spatial size, which lowers computation and makes the network less sensitive to small shifts. Deeper layers combine simple features into more complex ones, such as eyes or wheels.

## Transfer learning

Transfer learning reuses a network that was already trained on a large dataset such as ImageNet. Instead of training from scratch, the pretrained network's early layers are kept, and the final classification layer is replaced to match the new classes. With a small dataset, it is common to freeze the early layers and train only the new head; with more data, the whole network can be fine-tuned with a low learning rate. ResNet is a popular backbone because its residual connections make very deep networks easier to train.

## Data augmentation

Data augmentation creates new training examples by applying random changes to existing images, such as flips, rotations, crops and colour changes. It helps the model generalize and reduces overfitting when data is limited. Augmentation is applied only to the training set, never to the validation or test sets.

## Object detection and segmentation

Image classification assigns one label to a whole image. Object detection finds each object and draws a bounding box around it with a class label; YOLO (You Only Look Once) does this in a single pass, which makes it fast enough for real-time video. Semantic segmentation assigns a class to every pixel. U-Net is a segmentation architecture with an encoder that downsamples the image and a decoder that upsamples it back, joined by skip connections that keep fine detail.

## Retrieval-augmented generation

A large language model only knows what was in its training data. Retrieval-augmented generation (RAG) adds a search step: the user's question is embedded as a vector, the most similar passages are retrieved from a document collection, and those passages are placed in the prompt. The model then answers using that context. RAG reduces hallucinations and lets the model answer questions about private or recent documents without retraining.
