# 导入必备工具包
import torch
import numpy as np
from rich import print
from datasets import load_dataset
from transformers import AutoTokenizer
from ptune_config import *
from functools import partial


def convert_example(
        examples: dict,
        tokenizer,
        max_seq_len: int,
        max_label_len: int,
        p_embedding_num=6,
        train_mode=True,
        return_tensor=False
) -> dict:
    """
    将样本数据转换为模型接收的输入数据。

    Args:
        examples (dict): 训练数据样本, e.g. -> {
                                                "text": [
                                                            '娱乐	嗨放派怎么停播了',
                                                            '体育	世界杯为何迟迟不见宣传',
                                                            ...
                                                ]
                                            }
        max_label_len (int): 最大label长度，若没有达到最大长度，则padding为最大长度
        p_embedding_num (int): p-tuning token 的个数
        train_mode (bool): 训练阶段 or 推理阶段。
        return_tensor (bool): 是否返回tensor类型，如不是，则返回numpy类型。

    Returns:
        dict (str: np.array) -> tokenized_output = {
                            'input_ids': [[101, 3928, ...], [101, 4395, ...]],
                            'token_type_ids': [[0, 0, ...], [0, 0, ...]],
                            'mask_positions': [[5, 6, ...], [3, 4, ...]],
                            'mask_labels': [[183, 234], [298, 322], ...]
                        }
    """
    tokenized_output = {
        'input_ids': [],
        'attention_mask': [],
        'mask_positions': [],  # 记录label的位置（即MASK Token的位置）
        'mask_labels': []  # 记录MASK Token的原始值（即Label值）
    }
    """
    examples--》Dataset({
        features: ['text'],
        num_rows: 63
    })
    """
    # print(f'examples--》{examples}')
    # print("*"*80)
    """
    examples['text']--》Column(['电脑\t(1)这款笔记本外观感觉挺漂亮的，分量吗，对我
    来说不算沉。 , '水果\t很差的果，表面色泽就已经看到不新鲜啦，跟图片相比，简直一个天一个地，还有
    烂果，果大细不一致，小到哭。'...])
    """
    # print(f"examples['text']--》{examples['text']}")
    for i, example in enumerate(examples['text']):
        try:
            start_mask_position = 1  # 将 prompt token(s) 插在 [CLS] 之后

            if train_mode:
                label, content = example.strip().split('\t', 1) # 1 表示只切一次
                # print(f'label--》{label}') # label--》电脑
                """
                content--》(1)这款笔记本外观感觉挺漂亮的，分量吗，对我来说不算沉。 
                (2)安装了WindowsXP系统后，运行的速度挺快。发热量没有想象中那么大。可能尚未运行
                很耗资源的程序，没有感到内存的弊病。不过，1G的内存确实有点小。 
                (3)附赠的包很不错，挺有手感的。但是附赠的鼠标实在是太小了，幸好同时订了一个双飞
                燕的鼠标哟。
                """
                # print(f'content--》{content}')
            else:
                content = example.strip()
            # 对content进行编码
            encoded_inputs = tokenizer(
                text=content,
                truncation=True,
                max_length=max_seq_len, # 最大长度
                padding='max_length' #补齐最大长度
             )
        except:
            continue

        input_ids = encoded_inputs['input_ids']
        """
        encoded_inputs-->{'input_ids': [101, 113, 122, 114, 6821, 3621, 5011, 6381, 
            3315, 1912, 6225, 2697, 6230, 2923, 4023, 778, 4638, 8024, 1146, 7030, 1408, 
            8024, 2190, 2769, 3341, 6432, 679, 5050, 3756, 511, 113, 123, 114, 2128, 6163, 
            749, 100, 5143, 5320, 1400, 8024, 6817, 6121, 4638, 6862, 2428, 2923, 2571, 
            511, 1355, 4178, 7030, 3766, 3300, 2682, 6496, 704, 6929, 720, 102], 
            'token_type_ids': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 'attention_mask': [1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 
            1, 1]}
        """
        # print(f'encoded_inputs-->{encoded_inputs}')
        # print("*"*80)

        """
        input_ids-->[101, 113, 122, 114, 6821, 3621, 5011, 6381, 3315, 1912, 6225, 
            2697, 6230, 2923, 4023, 778, 4638, 8024, 1146, 7030, 1408, 8024, 2190, 2769, 
            3341, 6432, 679, 5050, 3756, 511, 113, 123, 114, 2128, 6163, 749, 100, 5143, 
            5320, 1400, 8024, 6817, 6121, 4638, 6862, 2428, 2923, 2571, 511, 1355, 4178, 
            7030, 3766, 3300, 2682, 6496, 704, 6929, 720, 102]
        """
        # print(f'input_ids-->{input_ids}') # input_ids就是原始的x(输入值)
        # print(f'原始的input_id的长度-->{len(input_ids)}') # 原始的input_id的长度-->60

        mask_tokens = ['[MASK]'] * max_label_len  # 1.生成 MASK Tokens, 和label长度一致
        # print(f'mask_tokens-->{mask_tokens}') # mask_tokens-->['[MASK]', '[MASK]']

        mask_ids = tokenizer.convert_tokens_to_ids(mask_tokens)  # token 转 id
        # print(f'mask_ids-->{mask_ids}') # mask_ids-->[103, 103]

        # 列表生成式: unused和bert-base-chinese下面的vocab.txt对应
        p_tokens = ["[unused{}]".format(i + 1) for i in range(p_embedding_num)]  # 2.构建 prompt token(s)
        # print(f'p_tokens-->{p_tokens}') # 里面是空的,但有数据, 是一个伪token: p_tokens-->['', '', '', '', '', '']

        p_tokens_ids = tokenizer.convert_tokens_to_ids(p_tokens)  # token 转 id
        # print(f'p_tokens_ids-->{p_tokens_ids}') # p_tokens_ids-->[1, 2, 3, 4, 5, 6], 对应vocab.txt中unused的索引

        tmp_input_ids = input_ids[:-1] # 不取最后一个值,剔除最后一个token
        # print(f'tmp_input_ids-->{len(tmp_input_ids)}') # tmp_input_ids-->59

        tmp_input_ids = tmp_input_ids[:max_seq_len - len(mask_ids) - len(p_tokens_ids)-1]  # 根据最大长度-p_token长度-label长度，裁剪content的长度, 给后面的伪token留空, 好进行拼接
        """
        tmp_input_ids1-->[101, 113, 122, 114, 6821, 3621, 5011, 6381, 3315, 1912, 6225,
            2697, 6230, 2923, 4023, 778, 4638, 8024, 1146, 7030, 1408, 8024, 2190, 2769, 
            3341, 6432, 679, 5050, 3756, 511, 113, 123, 114, 2128, 6163, 749, 100, 5143, 
            5320, 1400, 8024, 6817, 6121, 4638, 6862, 2428, 2923, 2571, 511, 1355, 4178]
        """
        # print(f'tmp_input_ids1-->{tmp_input_ids}')
        print(len(tmp_input_ids)) # 51

        tmp_input_ids = tmp_input_ids[:start_mask_position] + mask_ids + tmp_input_ids[
                                                                         # 3.插入 MASK -> [CLS][MASK][MASK]世界杯...[SEP]
                                                                         start_mask_position:]
        """
        tmp_input_ids2--[101, 103, 103, 113, 122, 114, 6821, 3621, 5011, 6381, 3315, 
            1912, 6225, 2697, 6230, 2923, 4023, 778, 4638, 8024, 1146, 7030, 1408, 8024, 
            2190, 2769, 3341, 6432, 679, 5050, 3756, 511, 113, 123, 114, 2128, 6163, 749, 
            100, 5143, 5320, 1400, 8024, 6817, 6121, 4638, 6862, 2428, 2923, 2571, 511, 
            1355, 4178]
        """
        # print(f'tmp_input_ids2--{tmp_input_ids}')
        # print(f'插入mask之后的数据长度tmp_input_ids2-->{len(tmp_input_ids)}') # 入mask之后的数据长度tmp_input_ids2-->53

        input_ids = tmp_input_ids + [input_ids[-1]]  # 补上[SEP]
        """
        input_ids11-->[101, 103, 103, 113, 122, 114, 6821, 3621, 5011, 6381, 3315, 
            1912, 6225, 2697, 6230, 2923, 4023, 778, 4638, 8024, 1146, 7030, 1408, 8024, 
            2190, 2769, 3341, 6432, 679, 5050, 3756, 511, 113, 123, 114, 2128, 6163, 749, 
            100, 5143, 5320, 1400, 8024, 6817, 6121, 4638, 6862, 2428, 2923, 2571, 511, 
            1355, 4178, 102]
        """
        # print(f'input_ids11-->{input_ids}')

        # 得到了最终的input_ids
        input_ids = p_tokens_ids + input_ids  # 4.插入 prompt -> [unused1][unused2]...[CLS][MASK]...[SEP]
        """
        input_ids插入模版之后的-->[1, 2, 3, 4, 5, 6, 101, 103, 103, 113, 122, 114, 
            6821, 3621, 5011, 6381, 3315, 1912, 6225, 2697, 6230, 2923, 4023, 778, 4638, 
            8024, 1146, 7030, 1408, 8024, 2190, 2769, 3341, 6432, 679, 5050, 3756, 511, 
            113, 123, 114, 2128, 6163, 749, 100, 5143, 5320, 1400, 8024, 6817, 6121, 4638, 
            6862, 2428, 2923, 2571, 511, 1355, 4178, 102]
        """
        # print(f'input_ids插入模版之后的-->{input_ids}')
        print(f'input_ids33-->{len(input_ids)}') # nput_ids33-->60

        # 得到最终的mask_positions
        mask_positions = [len(p_tokens_ids) + start_mask_position + i for  # 将 Mask Tokens 的位置记录下来
                          i in range(max_label_len)]
        # print(f'mask_positions--》{mask_positions}') # ask_positions--》[7, 8]

        tokenized_output['input_ids'].append(input_ids)
        # 如果输入需要token_type_ids，可以进行添加， token_type_ids表示句子类型
        if 'token_type_ids' in encoded_inputs:  # 兼容不需要 token_type_id 的模型, e.g. Roberta-Base
            tmp = encoded_inputs['token_type_ids']
            if 'token_type_ids' not in tokenized_output:
                tokenized_output['token_type_ids'] = [tmp]
            else:
                tokenized_output['token_type_ids'].append(tmp)

        # 修改attention——mask的0和1的位置
        # 得到最终的attention_mask
        attention_mask = get_attention_mask(input_ids)
        # print(f'修改完之后的attention_mask--》{attention_mask}')

        tokenized_output['attention_mask'].append(attention_mask)
        # 不修改位置（结果指标较低）
        # tokenized_output['attention_mask'].append(encoded_inputs['attention_mask'])

        tokenized_output['mask_positions'].append(mask_positions)

        if train_mode:
            mask_labels = tokenizer(text=label)  # label token 转 id
            mask_labels = mask_labels['input_ids'][1:-1]  # 丢掉[CLS]和[SEP]
            mask_labels = mask_labels[:max_label_len] # mask_label 超出截断
            mask_labels += [tokenizer.pad_token_id] * (max_label_len - len(mask_labels))  # mask_label 不足则 将 label 补到最长
            tokenized_output['mask_labels'].append(mask_labels)

    for k, v in tokenized_output.items():
        if return_tensor: # 是否返回tensor张量格式
            tokenized_output[k] = torch.LongTensor(v)
        else:
            tokenized_output[k] = np.array(v) # 返回array

    return tokenized_output


def get_attention_mask(alist):
    new_a = np.where(np.array(alist)>0, 1, 0) # 大于0的元素设置为1, 其他设置为0
    return new_a.tolist() # 数组转换成列表格式


if __name__ == '__main__':
    pc = ProjectConfig()
    train_dataset = load_dataset('text', data_files={'train': pc.train_path})
    # print(f'train_dataset==>{train_dataset}')
    # print(train_dataset['train']['text'])
    tokenizer = AutoTokenizer.from_pretrained(pc.pre_model)
    result = convert_example(examples=train_dataset['train'],
                    tokenizer=tokenizer,
                    max_seq_len=60,
                    max_label_len=2,
                    p_embedding_num=6)
    """
    {
    'input_ids': array([[   1,    2,    3, ..., 1355, 4178,  102],
       [   1,    2,    3, ...,    0,    0,    0],
       [   1,    2,    3, ...,    0,    0,    0],
       ...,
       [   1,    2,    3, ...,    0,    0,    0],
       [   1,    2,    3, ...,    0,    0,    0],
       [   1,    2,    3, ...,    0,    0,    0]]),
    'attention_mask': array([[1, 1, 1, ..., 1, 1, 1],
       [1, 1, 1, ..., 0, 0, 0],
       [1, 1, 1, ..., 0, 0, 0],
       ...,
       [1, 1, 1, ..., 0, 0, 0],
       [1, 1, 1, ..., 0, 0, 0],
       [1, 1, 1, ..., 0, 0, 0]]),
    'mask_positions': array([[7, 8],
       [7, 8],
       [7, 8],
      ,...
       [7, 8]]),
    'mask_labels': array([[4510, 5554],
       [3717, 3362],
       [2398, 3352],
       [ 741, 5093],
       ,...
       [3819, 3861]]),
    'token_type_ids': array([[0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       ...,
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0]])
}
    """
    # print(result)

    # # #
    new_func = partial(convert_example,
                       tokenizer=tokenizer,
                       max_seq_len=50,
                       max_label_len=2,
                       p_embedding_num=6)

    dataset = train_dataset.map(new_func, batched=True)
    """
    dataset---》DatasetDict({
    train: Dataset({
                features: ['text', 'input_ids', 'attention_mask', 'mask_positions', 
        'mask_labels', 'token_type_ids'],
                num_rows: 63
            })
        })
    """
    print(f'dataset---》{dataset}')
    a = dataset["train"][1]
    """
    {
    'text': 
'水果\t什么苹果啊，都没有苹果味，怪怪的味道，而且一点都不甜，超级难吃！',
    'input_ids': [
        1,
        2,
        3,
        4,
        5,
        6,
        101,
        103,
        103,
        784,
        720,
        5741,
        ,...
        8013,
        102,
        0,
        0,
        ,...
        0
    ],
    'attention_mask': [
        1,
       ,..
        0,
        0,
        ,...
    ],
    'mask_positions': [7, 8],
    'mask_labels': [3717, 3362],
    'token_type_ids': [
        0,
        0,
      ,...
    ]
}
    """
    print(a)

