"""Small deterministic CPU MLP with genuine soft cross-entropy supervision."""
from __future__ import annotations
import copy
import numpy as np
from .io import require
from .router_models import FoldPreprocessor


def masked_distribution(rewards: np.ndarray,mask: np.ndarray,temperature: float = .1) -> np.ndarray:
    """Stable masked soft targets, including signed and equal-reward cases."""
    from .rewards import soft_targets
    return soft_targets(rewards,mask,temperature)


def soft_cross_entropy(logits: object,targets: object,mask: object) -> object:
    """Use raw logits, mask before log-softmax, and avoid zero-times-infinity."""
    import torch
    masked=logits.masked_fill(~mask,-1e9)
    return -(targets*torch.log_softmax(masked,dim=1)).sum(dim=1).mean()


class SoftRouter:
    """CPU-only 32/16-unit network; checkpoint epoch chosen on inner data only."""
    def __init__(self,seed: int = 5401,hard_labels: bool = False,max_epochs: int = 160) -> None:
        self.seed=seed; self.hard_labels=hard_labels; self.max_epochs=max_epochs

    def _network(self,dimensions: int,outputs: int) -> object:
        import torch
        torch.manual_seed(self.seed); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        return torch.nn.Sequential(torch.nn.Linear(dimensions,32),torch.nn.ReLU(),torch.nn.Dropout(.1),
            torch.nn.Linear(32,16),torch.nn.ReLU(),torch.nn.Linear(16,outputs)).cpu()

    def _targets(self,rewards: np.ndarray,mask: np.ndarray) -> np.ndarray:
        values=masked_distribution(rewards,mask)
        if self.hard_labels:
            # Caller columns are already cost/action tie order.
            chosen=np.argmax(np.where(mask,rewards,-np.inf),axis=1)
            values=np.zeros_like(values); values[np.arange(len(values)),chosen]=1
        return values.astype(np.float32)

    def fit(self,x: np.ndarray,rewards: np.ndarray,mask: np.ndarray,inner_fit: np.ndarray,inner_stop: np.ndarray) -> 'SoftRouter':
        """Select epoch on inner-stop loss, then refit all outer-train rows."""
        import torch
        require(not set(inner_fit)&set(inner_stop) and set(inner_fit)|set(inner_stop)==set(range(len(x))),'Inner stopping split')
        target=self._targets(rewards,mask); t=torch.as_tensor(target); m=torch.as_tensor(mask,dtype=torch.bool)
        prep=FoldPreprocessor().fit(x[inner_fit]); z=torch.tensor(prep.transform(x),dtype=torch.float32)
        net=self._network(x.shape[1],rewards.shape[1]); optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
        best=float('inf'); best_epoch=1; stale=0; history=[]
        for epoch in range(1,self.max_epochs+1):
            net.train(); optimizer.zero_grad(); loss=soft_cross_entropy(net(z[inner_fit]),t[inner_fit],m); loss.backward(); optimizer.step()
            net.eval()
            with torch.no_grad(): val=float(soft_cross_entropy(net(z[inner_stop]),t[inner_stop],m))
            history.append(dict(epoch=epoch,inner_train_loss=float(loss.detach()),inner_stop_loss=val))
            if val<best-1e-6:
                best=val; best_epoch=epoch; stale=0
            else:
                stale+=1
            if stale>=20: break
        self.selected_epoch_=best_epoch; self.history_=history
        self.preprocessor=FoldPreprocessor().fit(x); z=torch.tensor(self.preprocessor.transform(x),dtype=torch.float32)
        self.network=self._network(x.shape[1],rewards.shape[1]); optimizer=torch.optim.AdamW(self.network.parameters(),lr=.003,weight_decay=.01)
        for _ in range(best_epoch):
            self.network.train(); optimizer.zero_grad(); loss=soft_cross_entropy(self.network(z),t,m); loss.backward(); optimizer.step()
        self.network.eval(); self.mask_=mask.copy()
        return self

    def predict(self,x: np.ndarray) -> np.ndarray:
        """Return routing logits, never calibrated quality estimates."""
        import torch
        self.network.eval()
        with torch.no_grad():
            return self.network(torch.tensor(self.preprocessor.transform(x),dtype=torch.float32)).numpy().astype(float)

    def save(self,path: object) -> None:
        """Save research-only preprocessing and CPU state dict, without registration."""
        import torch
        import joblib
        torch.save(self.network.state_dict(),str(path)+'.pt')
        joblib.dump(dict(preprocessor=self.preprocessor,seed=self.seed,hard_labels=self.hard_labels,
            selected_epoch=self.selected_epoch_,input_dim=len(self.preprocessor.mean_),
            output_dim=self.network[-1].out_features,mask=self.mask_,research_only=True),str(path)+'.joblib')

    @classmethod
    def load(cls,path: object) -> 'SoftRouter':
        """Reload only this experiment's trusted local research checkpoint."""
        import torch
        import joblib
        state=joblib.load(str(path)+'.joblib'); model=cls(state['seed'],state['hard_labels'])
        model.preprocessor=state['preprocessor']; model.selected_epoch_=state['selected_epoch']; model.mask_=state['mask']
        model.network=model._network(state['input_dim'],state['output_dim'])
        model.network.load_state_dict(torch.load(str(path)+'.pt',map_location='cpu',weights_only=True)); model.network.eval()
        return model
