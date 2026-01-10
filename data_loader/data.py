import torch
from torch.utils.data import Dataset
import random

class ModularArithmeticDataset(Dataset):
    """
    Dataset for modular arithmetic tasks as described in the Grokking paper.
    Format: a op b = c
    Input to model: [a, op, b, =]
    Target: c
    """
    def __init__(self, operation: str = 'add', p: int = 97, train: bool = True, train_fraction: float = 0.5, seed: int = 42):
        super().__init__()
        self.p = p
        self.operation = operation
        
        # Tokens:
        # 0..p-1: numbers
        # p: operation token
        # p+1: equals token
        # self.op_token = p
        self.eq_token = p
        self.vocab_size = p + 1
        
        data = []
        
        # Generate all pairs
        for x in range(p):
            for y in range(p):
                # Skip invalid inputs for division
                if operation == 'div' and y == 0:
                    continue
                    
                result = self._calculate_result(x, y)
                
                # Sequence: x, op, y, =
                # inp = [x, self.op_token, y, self.eq_token]
                inp = [x, y, self.eq_token]
                data.append((inp, result))
        
        # Shuffle and split
        random.seed(seed)
        random.shuffle(data)
        
        split_idx = int(len(data) * train_fraction)
        if train:
            self.data = data[:split_idx]
        else:
            self.data = data[split_idx:]
            
    def _calculate_result(self, x, y):
        if self.operation == 'add':
            return (x + y) % self.p
        elif self.operation == 'sub':
            return (x - y) % self.p
        elif self.operation == 'mul':
            return (x * y) % self.p
        elif self.operation == 'div':
            # Modular inverse using Fermat's Little Theorem: a^(p-2) = a^-1 (mod p)
            return (x * pow(y, self.p - 2, self.p)) % self.p
        else:
            raise ValueError(f"Unsupported operation: {self.operation}")
            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        inp, target = self.data[idx]
        return torch.tensor(inp, dtype=torch.long), torch.tensor(target, dtype=torch.long)

class DigitModularDataset(Dataset):
    """
    Dataset where numbers are represented by digits.
    Format: [d1_a, d0_a, d1_b, d0_b, =, d1_c, d0_c, EOS]
    Vocab: 0-9 (digits), 10 (=), 11 (EOS)
    """
    def __init__(self, operation: str = 'add', p: int = 97, train: bool = True, train_fraction: float = 0.2, seed: int = 42):
        super().__init__()
        self.p = p
        self.operation = operation
        self.op_token = 10
        self.eq_token = 11
        self.eos_token = 12
        self.vocab_size = 13

        data = []
        for x in range(p):
            for y in range(p):
                if operation == 'div' and y == 0: continue

                # Calculate result
                if operation == 'add': res = (x + y) % p
                elif operation == 'sub': res = (x - y) % p
                elif operation == 'mul': res = (x * y) % p
                elif operation == 'div': res = (x * pow(y, p - 2, p)) % p

                # Convert to fixed-width digits (2 digits for p=97)
                x_digits = [x // 10, x % 10]
                y_digits = [y // 10, y % 10]
                res_digits = [res // 10, res % 10]

                # Full sequence: a b = c EOS
                seq = x_digits + [self.op_token] + y_digits + [self.eq_token] + res_digits + [self.eos_token]
                data.append(seq)

        random.seed(seed)
        random.shuffle(data)
        split_idx = int(len(data) * train_fraction)
        self.data = data[:split_idx] if train else data[split_idx:]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = torch.tensor(self.data[idx], dtype=torch.long)
        # x: input sequence (remove last token)
        # y: target sequence (remove first token)
        return seq[:-1], seq[1:]

class LengthGeneralizationDataset(Dataset):
    """
    Dataset for length generalization experiment.
    Generates addition problems with numbers of variable lengths.
    Format: a + b = c EOS PAD...
    """
    def __init__(self, min_digits: int, max_digits: int, size: int = 10000, seed: int = 42, pad_len: int = 30):
        super().__init__()
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.size = size
        self.pad_len = pad_len

        # Vocab: 0-9, +, =, EOS, PAD
        self.op_token = 10
        self.eq_token = 11
        self.eos_token = 12
        self.pad_token = 13
        self.vocab_size = 14

        rng = random.Random(seed)
        self.data = []
        for _ in range(size):
            len_a = rng.randint(min_digits, max_digits)
            len_b = rng.randint(min_digits, max_digits)

            min_a = 10**(len_a - 1) if len_a > 1 else 0
            max_a = 10**len_a - 1
            a = rng.randint(min_a, max_a)

            min_b = 10**(len_b - 1) if len_b > 1 else 0
            max_b = 10**len_b - 1
            b = rng.randint(min_b, max_b)

            res = a + b

            a_digits = [int(d) for d in str(a)]
            b_digits = [int(d) for d in str(b)]
            res_digits = [int(d) for d in str(res)]

            # Sequence: a + b = c EOS
            seq = a_digits + [self.op_token] + b_digits + [self.eq_token] + res_digits + [self.eos_token]

            # Padding
            if len(seq) < pad_len:
                seq = seq + [self.pad_token] * (pad_len - len(seq))
            else:
                seq = seq[:pad_len]

            self.data.append(seq)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = torch.tensor(self.data[idx], dtype=torch.long)
        return seq[:-1], seq[1:]

class InfiniteAdditionDataset(Dataset):
    """
    Infinite Dataset for length generalization.
    Generates data on-the-fly in __getitem__ to prevent overfitting.
    This forces the model to generalize immediately (no grokking delay).
    """
    def __init__(self, min_digits: int, max_digits: int, epoch_size: int = 100000, pad_len: int = 32):
        super().__init__()
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.epoch_size = epoch_size
        self.pad_len = pad_len

        self.op_token = 10
        self.eq_token = 11
        self.eos_token = 12
        self.pad_token = 13
        self.vocab_size = 14

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx):
        # Generate random length on the fly
        len_a = random.randint(self.min_digits, self.max_digits)
        len_b = random.randint(self.min_digits, self.max_digits)

        min_a = 10**(len_a - 1) if len_a > 1 else 0
        max_a = 10**len_a - 1
        a = random.randint(min_a, max_a)

        min_b = 10**(len_b - 1) if len_b > 1 else 0
        max_b = 10**len_b - 1
        b = random.randint(min_b, max_b)

        res = a + b

        a_digits = [int(d) for d in str(a)]
        b_digits = [int(d) for d in str(b)]
        res_digits = [int(d) for d in str(res)]

        # Sequence: a + b = c EOS
        seq = a_digits + [self.op_token] + b_digits + [self.eq_token] + res_digits + [self.eos_token]

        # Padding
        if len(seq) < self.pad_len:
            seq = seq + [self.pad_token] * (self.pad_len - len(seq))
        else:
            seq = seq[:self.pad_len]
            
        seq = torch.tensor(seq, dtype=torch.long)
        return seq[:-1], seq[1:]

class CoTAdditionDataset(Dataset):
    """
    Dataset for Chain of Thought addition.
    Performs column-wise addition and outputs the sum digit and carry for each step.
    Format: a + b = <THINK> d0 c1 d1 c2 ... dn cn+1 <THINK> res EOS
    Where d0 is the least significant digit of the sum, and c1 is the carry to the next position.
    The CoT is wrapped in think tokens, followed by the final result (MSD first).
    """
    def __init__(self, min_digits: int, max_digits: int, epoch_size: int = 100000, pad_len: int = 60):
        super().__init__()
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.epoch_size = epoch_size
        self.pad_len = pad_len

        self.op_token = 10
        self.eq_token = 11
        self.eos_token = 12
        self.pad_token = 13
        self.think_token = 14
        self.vocab_size = 15

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx):
        # Generate random numbers
        len_a = random.randint(self.min_digits, self.max_digits)
        len_b = random.randint(self.min_digits, self.max_digits)

        min_a = 10**(len_a - 1) if len_a > 1 else 0
        max_a = 10**len_a - 1
        a = random.randint(min_a, max_a)

        min_b = 10**(len_b - 1) if len_b > 1 else 0
        max_b = 10**len_b - 1
        b = random.randint(min_b, max_b)

        res = a + b
        res_digits = [int(d) for d in str(res)]

        a_digits = [int(d) for d in str(a)]
        b_digits = [int(d) for d in str(b)]
        
        # Reverse for column-wise processing
        a_rev = a_digits[::-1]
        b_rev = b_digits[::-1]
        
        cot_tokens = []
        carry = 0
        max_len = max(len(a_digits), len(b_digits))
        
        i = 0
        while i < max_len or carry > 0:
            val_a = a_rev[i] if i < len(a_rev) else 0
            val_b = b_rev[i] if i < len(b_rev) else 0
            
            total = val_a + val_b + carry
            digit = total % 10
            carry = total // 10
            
            cot_tokens.extend([digit, carry])
            i += 1
            
        # Sequence: a + b = <THINK> d0 c1 ... <THINK> res EOS
        seq = a_digits + [self.op_token] + b_digits + [self.eq_token] + \
              [self.think_token] + cot_tokens + [self.think_token] + \
              res_digits + [self.eos_token]
        
        # Padding
        if len(seq) < self.pad_len:
            seq = seq + [self.pad_token] * (self.pad_len - len(seq))
        else:
            seq = seq[:self.pad_len]
            
        seq = torch.tensor(seq, dtype=torch.long)
        return seq[:-1], seq[1:]

class IncrementDataset(Dataset):
    """
    Dataset to teach the model to add 1 to a number (increment).
    Format: n + 1 = <THINK> ... <THINK> n+1 EOS
    """
    def __init__(self, min_digits: int, max_digits: int, epoch_size: int = 100000, pad_len: int = 60):
        super().__init__()
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.epoch_size = epoch_size
        self.pad_len = pad_len

        self.op_token = 10   # +
        self.eq_token = 11   # =
        self.eos_token = 12  # EOS
        self.pad_token = 13  # PAD
        self.think_token = 14 # <THINK>
        self.vocab_size = 15

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx):
        # Generate random number
        length = random.randint(self.min_digits, self.max_digits)
        min_val = 10**(length - 1) if length > 1 else 0
        max_val = 10**length - 1
        a = random.randint(min_val, max_val)
        
        # We are adding 1
        b = 1
        res = a + b
        
        a_digits = [int(d) for d in str(a)]
        b_digits = [1]
        res_digits = [int(d) for d in str(res)]
        
        # CoT: Column-wise addition of a + 1
        a_rev = a_digits[::-1]
        
        cot_tokens = []
        carry = 0
        
        # First digit addition
        val_a = a_rev[0]
        total = val_a + 1
        digit = total % 10
        carry = total // 10
        cot_tokens.extend([digit, carry])
        
        # Subsequent digits
        i = 1
        while i < len(a_rev) or carry > 0:
            val_a = a_rev[i] if i < len(a_rev) else 0
            total = val_a + carry
            digit = total % 10
            carry = total // 10
            cot_tokens.extend([digit, carry])
            i += 1
            
        # Sequence
        seq = a_digits + [self.op_token] + b_digits + [self.eq_token] + \
              [self.think_token] + cot_tokens + [self.think_token] + \
              res_digits + [self.eos_token]

        # Padding
        if len(seq) < self.pad_len:
            seq = seq + [self.pad_token] * (self.pad_len - len(seq))
        else:
            seq = seq[:self.pad_len]
            
        seq = torch.tensor(seq, dtype=torch.long)
        return seq[:-1], seq[1:]
