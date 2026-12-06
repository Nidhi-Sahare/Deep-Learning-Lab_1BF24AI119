import argparse
import copy
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Subset


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def descent_demo():
    x=torch.linspace(-2,2,20).unsqueeze(1)
    y=3*x+1
    for batch in (20,1,5):
        w=torch.zeros(1,requires_grad=True)
        b=torch.zeros(1,requires_grad=True)
        for _ in range(40):
            for ids in torch.randperm(len(x)).split(batch):
                loss=((w*x[ids]+b-y[ids])**2).mean()
                loss.backward()
                with torch.no_grad():
                    w-=0.05*w.grad
                    b-=0.05*b.grad
                w.grad.zero_()
                b.grad.zero_()
        print(f'batch_size={batch},weight={w.item():.3f},bias={b.item():.3f}')


class MLP(nn.Module):
    def __init__(self,dropout=0.0,residual=False):
        super().__init__()
        self.start=nn.Sequential(nn.Flatten(),nn.Linear(784,128),nn.ReLU())
        self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(128,128),nn.ReLU(),nn.Dropout(dropout)) for _ in range(2)])
        self.residual=residual
        self.head=nn.Linear(128,10)

    def forward(self,x):
        x=self.start(x)
        for block in self.blocks:
            y=block(x)
            x=x+y if self.residual else y
        return self.head(x)


def run_case(name,loaders,epochs=6,optimizer='adam',schedule=False,dropout=0,l2=0,residual=False,patience=2,history=None):
    model=MLP(dropout,residual)
    opt={'sgd':lambda:torch.optim.SGD(model.parameters(),lr=0.05,momentum=0.9),
         'adam':lambda:torch.optim.Adam(model.parameters(),lr=0.001),
         'rmsprop':lambda:torch.optim.RMSprop(model.parameters(),lr=0.001)}[optimizer]()
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=2,gamma=0.5) if schedule else None
    best=float('inf')
    best_state=None
    no_gain=0
    for epoch in range(epochs):
        model.train()
        train_loss=0
        for x,y in loaders[0]:
            opt.zero_grad()
            output=model(x)
            loss=nn.functional.cross_entropy(output,y)+l2*sum(p.square().sum() for p in model.parameters())
            loss.backward()
            opt.step()
            train_loss+=loss.item()*len(y)
        model.eval()
        total=correct=0
        val_loss=0
        with torch.no_grad():
            for x,y in loaders[1]:
                output=model(x)
                val_loss+=nn.functional.cross_entropy(output,y,reduction='sum').item()
                correct+=(output.argmax(1)==y).sum().item()
                total+=len(y)
        val_loss/=total
        val_accuracy=correct/total
        print(f'{name},epoch={epoch+1},train_loss={train_loss/len(loaders[0].dataset):.4f},val_loss={val_loss:.4f},val_acc={val_accuracy:.3f}')
        if history is not None:
            history.append((val_loss,val_accuracy))
        if val_loss<best-1e-4:
            best=val_loss
            best_state=copy.deepcopy(model.state_dict())
            no_gain=0
        else:
            no_gain+=1
        if scheduler:
            scheduler.step()
        if no_gain>=patience:
            print(f'{name},early_stop={epoch+1}')
            break
    model.load_state_dict(best_state)
    return model


def plot_validation(histories):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    groups = {
        'Optimizers and schedules': ('sgd_constant','sgd_scheduled','adam_constant','adam_scheduled','rmsprop'),
        'Architecture and regularization': ('adam_constant','dropout','l2','residual','augmentation'),
    }
    labels = {
        'sgd_constant': 'SGD', 'sgd_scheduled': 'SGD + schedule',
        'adam_constant': 'Adam', 'adam_scheduled': 'Adam + schedule',
        'rmsprop': 'RMSprop', 'dropout': 'Dropout', 'l2': 'L2',
        'residual': 'Residual MLP', 'augmentation': 'Augmentation',
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey='row', layout='constrained')
    for column, (title, cases) in enumerate(groups.items()):
        for name in cases:
            loss, accuracy = zip(*histories[name])
            epochs = range(1, len(loss)+1)
            axes[0,column].plot(epochs, accuracy, marker='o', label=labels[name])
            axes[1,column].plot(epochs, loss, marker='o')
        axes[0,column].set_title(title)
        axes[0,column].legend(fontsize=8, ncols=2)
        axes[0,column].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1,column].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Validation accuracy')
    axes[1,0].set_ylabel('Validation loss')
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.set_xticks(range(1, max(map(len, histories.values()))+1))
    fig.suptitle('Fashion-MNIST validation curves')
    fig.savefig('fashion_mnist_curves.png', dpi=130)
    plt.close(fig)
    print('saved=fashion_mnist_curves.png')


def fashion_loaders(n=2400,batch=64,augment=False):
    from torchvision import datasets,transforms
    training=transforms.Compose(([transforms.RandomAffine(10,translate=(0.08,0.08))] if augment else [])+[transforms.ToTensor()])
    base=datasets.FashionMNIST('data',train=True,download=True,transform=training)
    valid=datasets.FashionMNIST('data',train=True,download=True,transform=transforms.ToTensor())
    ids=torch.randperm(len(base),generator=torch.Generator().manual_seed(42)).tolist()
    train=DataLoader(Subset(base,ids[:n]),batch_size=batch,shuffle=True)
    val=DataLoader(Subset(valid,ids[n:n+600]),batch_size=128)
    return train,val


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--epochs',type=int,default=6)
    args=parser.parse_args()
    seed_all()
    descent_demo()
    if args.demo:
        x=torch.rand(64,1,28,28)
        y=torch.randint(0,10,(64,))
        loader=DataLoader(TensorDataset(x,y),batch_size=16)
        out=MLP(residual=True)(x)
        assert out.shape==(64,10)
        print('mlp_smoke_test=passed,output_shape='+str(tuple(out.shape)))
        return
    base=fashion_loaders()
    cases=[('sgd_constant',dict(optimizer='sgd')),
           ('sgd_scheduled',dict(optimizer='sgd',schedule=True)),
           ('adam_constant',dict(optimizer='adam')),
           ('adam_scheduled',dict(optimizer='adam',schedule=True)),
           ('rmsprop',dict(optimizer='rmsprop')),
           ('dropout',dict(dropout=0.3)),
           ('l2',dict(l2=1e-5)),
           ('residual',dict(residual=True))]
    histories = {}
    for name,config in cases:
        seed_all()
        histories[name] = []
        run_case(name,base,args.epochs,history=histories[name],**config)
    seed_all()
    histories['augmentation'] = []
    run_case('augmentation',fashion_loaders(augment=True),args.epochs,history=histories['augmentation'])
    plot_validation(histories)


if __name__=='__main__':
    main()
