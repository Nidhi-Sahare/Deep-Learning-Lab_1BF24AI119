import argparse
import io
import urllib.request
import zipfile
import numpy as np


class NumpyRNN:
    def __init__(self,input_size,hidden_size,classes,seed=42):
        rng=np.random.default_rng(seed)
        self.Wx=rng.normal(0,0.12,(hidden_size,input_size))
        self.Wh=rng.normal(0,0.12,(hidden_size,hidden_size))
        self.b=np.zeros(hidden_size)
        self.Wy=rng.normal(0,0.12,(classes,hidden_size))
        self.by=np.zeros(classes)

    def forward(self,x):
        states=[np.zeros(self.Wh.shape[0])]
        for step in x:
            states.append(np.tanh(self.Wx@step+self.Wh@states[-1]+self.b))
        logits=self.Wy@states[-1]+self.by
        probs=np.exp(logits-logits.max())
        probs/=probs.sum()
        return probs,states

    def gradients(self,x,target):
        probs,states=self.forward(x)
        loss=-np.log(probs[target]+1e-12)
        delta=probs.copy()
        delta[target]-=1
        g={name:np.zeros_like(getattr(self,name)) for name in ('Wx','Wh','b','Wy','by')}
        g['Wy']=np.outer(delta,states[-1])
        g['by']=delta
        dh=self.Wy.T@delta
        for t in reversed(range(len(x))):
            dt=dh*(1-states[t+1]**2)
            g['Wx']+=np.outer(dt,x[t])
            g['Wh']+=np.outer(dt,states[t])
            g['b']+=dt
            dh=self.Wh.T@dt
        return loss,g

    def train_one(self,x,y,lr=0.01):
        loss,g=self.gradients(x,y)
        norm=np.sqrt(sum((value**2).sum() for value in g.values()))
        for name,value in g.items():
            setattr(self,name,getattr(self,name)-lr*value*min(1,5/(norm+1e-9)))
        return loss


def check_gradient(model,x,y,eps=1e-5):
    _,grad=model.gradients(x,y)
    analytic=grad['Wx'][0,0]
    old=model.Wx[0,0]
    model.Wx[0,0]=old+eps
    plus=-np.log(model.forward(x)[0][y]+1e-12)
    model.Wx[0,0]=old-eps
    minus=-np.log(model.forward(x)[0][y]+1e-12)
    model.Wx[0,0]=old
    numeric=(plus-minus)/(2*eps)
    print(f'analytic_gradient={analytic:.8f},numeric_gradient={numeric:.8f},error={abs(analytic-numeric):.2e}')
    assert abs(analytic-numeric)<1e-5


def load_digits(limit=300):
    import librosa
    url='https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip'
    with urllib.request.urlopen(url,timeout=60) as response:
        archive=zipfile.ZipFile(io.BytesIO(response.read()))
    names=[name for name in archive.namelist() if '/recordings/' in name and name.endswith('.wav')]
    rng=np.random.default_rng(42)
    rng.shuffle(names)
    samples=[]
    for name in names[:limit]:
        signal,sr=librosa.load(io.BytesIO(archive.read(name)),sr=8000)
        mfcc=librosa.feature.mfcc(y=signal,sr=sr,n_mfcc=13,hop_length=160)
        sequence=mfcc.T[:40]
        sequence=(sequence-sequence.mean(axis=0))/(sequence.std(axis=0)+1e-5)
        if len(sequence)<40:
            sequence=np.pad(sequence,((0,40-len(sequence)),(0,0)))
        label=int(name.split('/')[-1].split('_')[0])
        samples.append((sequence,label))
    return samples


def train_digits(epochs=3):
    data=load_digits()
    split=int(len(data)*0.8)
    train,test=data[:split],data[split:]
    model=NumpyRNN(13,32,10)
    losses=[]
    accuracies=[]
    for epoch in range(epochs):
        loss=np.mean([model.train_one(x,y,lr=0.004) for x,y in train])
        accuracy=np.mean([model.forward(x)[0].argmax()==y for x,y in test])
        losses.append(loss)
        accuracies.append(accuracy)
        print(f'epoch={epoch+1},loss={loss:.3f},digit_accuracy={accuracy:.3f}')
    import matplotlib.pyplot as plt
    _,states=model.forward(test[0][0])
    fig, ax = plt.subplots(figsize=(7,3.5), layout='constrained')
    ax.plot(np.array(states)[1:,:5], label=[f'Unit {i}' for i in range(1,6)])
    ax.set(title='First five RNN hidden units', xlabel='MFCC frame', ylabel='Hidden activation')
    ax.legend(ncols=5, loc='lower center', fontsize=8)
    fig.savefig('hidden_states.png',dpi=130)
    plt.close(fig)
    print('saved=hidden_states.png')
    if losses:
        plot_learning_curves(losses,accuracies)


def plot_learning_curves(losses,accuracies):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    epochs = range(1,len(losses)+1)
    fig, (loss_ax,accuracy_ax) = plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    loss_ax.plot(epochs,losses,marker='o')
    loss_ax.set(title='Training loss', ylabel='Mean cross-entropy')
    accuracy_ax.plot(epochs,accuracies,marker='o',color='#31825d')
    accuracy_ax.set(title='Test accuracy', ylabel='Correct predictions', ylim=(0,max(0.1,max(accuracies)*1.15)))
    accuracy_ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (loss_ax,accuracy_ax):
        ax.set(xlabel='Epoch', xticks=list(epochs))
        ax.grid(alpha=0.25)
    fig.suptitle('Free Spoken Digit Dataset learning curves')
    fig.savefig('spoken_digit_learning_curves.png',dpi=130)
    plt.close(fig)
    print('saved=spoken_digit_learning_curves.png')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--demo',action='store_true')
    p.add_argument('--epochs',type=int,default=3)
    args=p.parse_args()
    rng=np.random.default_rng(7)
    model=NumpyRNN(3,5,2)
    sample=rng.normal(size=(4,3))
    check_gradient(model,sample,1)
    print('loss_before=',round(model.gradients(sample,1)[0],5))
    for _ in range(30):
        model.train_one(sample,1,lr=0.1)
    print('loss_after=',round(model.gradients(sample,1)[0],5))
    if not args.demo:
        train_digits(args.epochs)


if __name__=='__main__':
    main()
