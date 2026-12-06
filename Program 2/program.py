import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset


def conv2d(image,kernel,stride=1,padding=0):
    image=np.pad(image,((padding,padding),(padding,padding)))
    kh,kw=kernel.shape
    height=(image.shape[0]-kh)//stride+1
    width=(image.shape[1]-kw)//stride+1
    result=np.empty((height,width))
    for i in range(height):
        for j in range(width):
            result[i,j]=np.sum(image[i*stride:i*stride+kh,j*stride:j*stride+kw]*kernel)
    return result


def maxpool(image,size=2,stride=2):
    height=(image.shape[0]-size)//stride+1
    width=(image.shape[1]-size)//stride+1
    result=np.empty((height,width))
    for i in range(height):
        for j in range(width):
            result[i,j]=np.max(image[i*stride:i*stride+size,j*stride:j*stride+size])
    return result


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                    nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(64*8*8,128),nn.ReLU(),nn.Linear(128,10))

    def forward(self,x):
        return self.classifier(self.features(x))


def hub_info():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    dataset=load_dataset('uoft-cs/cifar10',split='train[:5]')
    card=HfApi().dataset_info('uoft-cs/cifar10')
    print('hub_dataset=',card.id,'sample_count=',len(dataset),'columns=',dataset.column_names)
    print('model_card_reference=https://huggingface.co/google/mobilenet_v2_1.0_224')


def train(epochs=3,n=4000):
    from torchvision import datasets,transforms
    torch.manual_seed(42)
    transform=transforms.ToTensor()
    train_set=Subset(datasets.CIFAR10('data',train=True,download=True,transform=transform),range(n))
    test_set=Subset(datasets.CIFAR10('data',train=False,download=True,transform=transform),range(1000))
    model=CNN()
    optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
    for epoch in range(epochs):
        model.train()
        for x,y in DataLoader(train_set,batch_size=64,shuffle=True):
            optimizer.zero_grad()
            loss=nn.functional.cross_entropy(model(x),y)
            loss.backward()
            optimizer.step()
        model.eval()
        total=correct=0
        with torch.no_grad():
            for x,y in DataLoader(test_set,batch_size=128):
                correct+=(model(x).argmax(1)==y).sum().item()
                total+=len(y)
        print(f'epoch={epoch+1},test_accuracy={correct/total:.3f}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--epochs',type=int,default=3)
    args=parser.parse_args()
    image=np.arange(25,dtype=float).reshape(5,5)
    kernel=np.ones((3,3))/9
    for size,stride,pad in [(3,1,0),(3,2,1),(2,1,0)]:
        print(f'kernel={size},stride={stride},padding={pad},shape={conv2d(image,np.ones((size,size)),stride,pad).shape}')
    print('convolution=\n',conv2d(image,kernel))
    print('maxpool=\n',maxpool(image))
    assert CNN()(torch.randn(2,3,32,32)).shape==(2,10)
    print('cnn_smoke_test=passed')
    if not args.demo:
        hub_info()
        train(args.epochs)


if __name__=='__main__':
    main()