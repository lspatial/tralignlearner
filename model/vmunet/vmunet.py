from .vmamba import VSSM
import torch
from torch import nn


class VMUNet(nn.Module):
    def __init__(self, 
                 input_channels=3, 
                 num_classes=1,
                 depths=[2, 2, 9, 2], 
                 depths_decoder=[2, 9, 2, 2],
                 drop_path_rate=0.2,
                 load_ckpt_path=None,
                ):
        super().__init__()

        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes

        self.vmunet = VSSM(in_chans=input_channels,
                           num_classes=num_classes,
                           depths=depths,
                           depths_decoder=depths_decoder,
                           drop_path_rate=drop_path_rate,
                        )
    
    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        logits = self.vmunet(x)
        return logits 
#        if self.num_classes == 1: return torch.sigmoid(logits)
#        else: return logits
    
    def load_from(self):
        if self.load_ckpt_path is not None:
            model_dict = self.vmunet.state_dict()
            modelCheckpoint = torch.load(self.load_ckpt_path)
            pretrained_dict = modelCheckpoint['model']
            # 过滤操作
            new_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys()}
            model_dict.update(new_dict)
            # 打印出来，更新了多少的参数
            print('Total model_dict: {}, Total pretrained_dict: {}, update: {}'.format(len(model_dict), len(pretrained_dict), len(new_dict)))
            self.vmunet.load_state_dict(model_dict)

            not_loaded_keys = [k for k in pretrained_dict.keys() if k not in new_dict.keys()]
            print('Not loaded keys:', not_loaded_keys)
            print("encoder loaded finished!")

            model_dict = self.vmunet.state_dict()
            modelCheckpoint = torch.load(self.load_ckpt_path)
            pretrained_odict = modelCheckpoint['model']
            pretrained_dict = {}
            for k, v in pretrained_odict.items():
                if 'layers.0' in k: 
                    new_k = k.replace('layers.0', 'layers_up.3')
                    pretrained_dict[new_k] = v
                elif 'layers.1' in k: 
                    new_k = k.replace('layers.1', 'layers_up.2')
                    pretrained_dict[new_k] = v
                elif 'layers.2' in k: 
                    new_k = k.replace('layers.2', 'layers_up.1')
                    pretrained_dict[new_k] = v
                elif 'layers.3' in k: 
                    new_k = k.replace('layers.3', 'layers_up.0')
                    pretrained_dict[new_k] = v
            # 过滤操作
            new_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys()}
            model_dict.update(new_dict)
            # 打印出来，更新了多少的参数
            print('Total model_dict: {}, Total pretrained_dict: {}, update: {}'.format(len(model_dict), len(pretrained_dict), len(new_dict)))
            self.vmunet.load_state_dict(model_dict)
            
            # 找到没有加载的键(keys)
            not_loaded_keys = [k for k in pretrained_dict.keys() if k not in new_dict.keys()]
            print('Not loaded keys:', not_loaded_keys)
            print("decoder loaded finished!")

    def load_full_ckpt(self, path=None, verbose=True, min_ratio=0.5):
        path = path or self.load_ckpt_path
        if path is None:
            return self
        sd = torch.load(path, map_location='cpu')
        for key in ('model', 'model_state_dict', 'state_dict'):  # unwrap if nested
            if isinstance(sd, dict) and key in sd:
                sd = sd[key]; break

        msd = self.state_dict()   # wrapper keys start with 'vmunet.'

        def fix(k):
            if k.startswith('module.'):
                k = k[7:]
            if k in msd:
                return k
            if 'vmunet.' + k in msd:   # ckpt saved from bare VSSM
                return 'vmunet.' + k
            return k
        sd = {fix(k): v for k, v in sd.items()}

        ok = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
        bad = [k for k in sd if k not in ok]
        if len(ok) < min_ratio * len(msd):
            raise RuntimeError(f'Only {len(ok)}/{len(msd)} tensors matched; check key names. '
                                f'ckpt keys: {list(sd)[:3]}, model keys: {list(msd)[:3]}')
        msd.update(ok)
        self.load_state_dict(msd)
        if verbose:
            print(f'loaded {len(ok)}/{len(msd)} tensors | skipped {len(bad)}: {bad[:8]}')
        return self
                