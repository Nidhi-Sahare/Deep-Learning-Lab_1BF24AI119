## Question

Residual connections, fine-tuning and Grad-CAM

Compares plain and residual convolution blocks with batch normalization and augmentation. Evaluates pretrained MobileNetV3-small as a frozen feature extractor versus partial fine-tuning, and saves feature-map and Grad-CAM plots.

## Output

![Program 3 notebook output](output.png)

![Frozen MobileNetV3 feature map and Grad-CAM](frozen_feature_gradcam.png)

![Partially fine-tuned MobileNetV3 feature map and Grad-CAM](partial_feature_gradcam.png)

![Plain and residual CNN accuracy and MobileNetV3 transfer results](cifar10_model_comparison.png)
