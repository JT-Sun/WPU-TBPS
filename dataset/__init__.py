from torchvision import transforms as T

from .re_dataset import re_test_dataset, re_train_dataset

# Channel statistics from APTM.
STATS = {
    'cuhk': ((.38901278, .3651612, .34836376), (.24344306, .23738699, .23368555)),
    'icfg': ((.30941582, .28956893, .30347288), (.25849792, .24547698, .2366199)),
    'rstp': ((.27722597, .26065794, .3036557), (.2609547, .2508087, .25293276)),
    'gene': ((.4416847, .41812873, .4237452), (.3088255, .29743394, .301009)),
}


def create_dataset(config, evaluate=False):
    side = config['image_res']
    ops = [T.Resize((side, side), interpolation=T.InterpolationMode.BICUBIC)]
    if not evaluate:
        ops.extend([T.RandomHorizontalFlip(), T.RandAugment(num_ops=2, magnitude=7)])
    ops.extend([T.ToTensor(), T.Normalize(*STATS[config['dataset']])])
    if not evaluate:
        ops.append(T.RandomErasing(p=config['erasing_p']))
    dataset = re_test_dataset if evaluate else re_train_dataset
    return dataset(config, T.Compose(ops))
