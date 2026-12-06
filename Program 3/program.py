import argparse
import copy
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset


class Block(nn.Module):
    def __init__(self,channels,residual=False):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,bias=False),nn.BatchNorm2d(channels),nn.ReLU(),
                                  nn.Conv2d(channels,channels,3,padding=1,bias=False),nn.BatchNorm2d(channels))
        self.residual=residual

    def forward(self,x):
        y=self.layers(x)
        return torch.relu(x+y if self.residual else y)


class SmallCNN(nn.Module):
    def __init__(self,residual=False):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),Block(32,residual),nn.MaxPool2d(2),
                                    nn.Conv2d(32,64,3,padding=1),nn.ReLU(),Block(64,residual),nn.AdaptiveAvgPool2d(1))
        self.classifier=nn.Linear(64,10)

    def forward(self,x):
        return self.classifier(self.features(x).flatten(1))


def loaders(n=2000,augment=False,pretrained=False):
    from torchvision import datasets,transforms
    size=224 if pretrained else 32
    transform=[transforms.Resize((size,size))]
    if augment:
        transform.extend([transforms.RandomHorizontalFlip(),transforms.RandomCrop(size,padding=4)])
    transform.extend([transforms.ToTensor(),transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.243,0.261))])
    eval_transform=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
                                       transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.243,0.261))])
    ds=datasets.CIFAR10('data',train=True,download=True,transform=transforms.Compose(transform))
    test=datasets.CIFAR10('data',train=False,download=True,transform=eval_transform)
    return DataLoader(Subset(ds,range(n)),batch_size=32,shuffle=True),DataLoader(Subset(test,range(500)),batch_size=64)


def transfer_model(mode):
    from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
    model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad=False
    if mode=='partial':
        for param in model.features[-2:].parameters():
            param.requires_grad=True
    model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,10)
    return model


def fit(model,training,testing,epochs=2):
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=0.001)
    for epoch in range(epochs):
        model.train()
        for x,y in training:
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(x),y)
            loss.backward()
            opt.step()
        model.eval()
        correct=total=0
        with torch.no_grad():
            for x,y in testing:
                correct+=(model(x).argmax(1)==y).sum().item()
                total+=len(y)
        print(f'epoch={epoch+1},accuracy={correct/total:.3f}')
    return model


def explain(model,x,name):
    import matplotlib.pyplot as plt
    target=next(m for m in model.modules() if isinstance(m,nn.Conv2d))
    store={}
    def save_features(module,inputs,output):
        store['features']=output
        output.retain_grad()
    handle=target.register_forward_hook(save_features)
    model.eval()
    logits=model(x.detach().requires_grad_(True))
    logits[0,logits.argmax(1).item()].backward()
    maps=store['features'].detach()[0]
    grads=store['features'].grad.detach()[0]
    weights=grads.mean((1,2))
    cam=torch.relu((weights[:,None,None]*maps).sum(0))
    cam=nn.functional.interpolate(cam[None,None],size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0]
    cam=(cam-cam.min())/(cam.max()-cam.min()+1e-6)
    fig,axes=plt.subplots(1,2,figsize=(7,3))
    axes[0].imshow(maps[0].numpy(),cmap='viridis')
    axes[0].set_title('Feature map')
    axes[1].imshow(cam.detach().numpy(),cmap='hot')
    axes[1].set_title('Grad-CAM')
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(name,dpi=120)
    plt.close(fig)
    handle.remove()
    print('saved='+name)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--epochs',type=int,default=2)
    args=parser.parse_args()
    torch.manual_seed(42)
    if args.demo:
        x=torch.randn(1,3,32,32)
        for residual in (False,True):
            model=SmallCNN(residual)
            assert model(x).shape==(1,10)
            explain(model,x,'feature_gradcam_demo.png')
        print('plain_and_residual_smoke_test=passed')
        return
    for residual in (False,True):
        print('model='+('residual' if residual else 'plain'))
        train,test=loaders(augment=True)
        fit(SmallCNN(residual),train,test,args.epochs)
    for mode in ('frozen','partial'):
        print('transfer='+mode)
        train,test=loaders(n=1200,pretrained=True)
        model=fit(transfer_model(mode),train,test,1)
        x,_=next(iter(test))
        explain(model,x[:1],f'{mode}_feature_gradcam.png')


if __name__=='__main__':
    main()