## Implementation of Ant V5

### Installation

Run to install all requirements:
```bash
start setup.bat
```

Install torch according to your specific version of CUDA or use:
```bash
env\Scripts\activate
pip install torch torchvision
```

### Runnable Scripts

**Train the model:**
activate enviroment and run
```bash
python ppo.py
```

**Test the model:**
```bash
python ppotest.py
```

