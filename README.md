# [=] AbstractIntegratedModule 

**Custom made specialized Deep-learning Python framework that provides external memory module for machine-learning models working in edge systems**
_________________________________________________________________________________________________

<img width="800" height="400" alt="Energy_Consumption_Training py - Desktop - Visual Studio Code 18_10_2026 12_57_26" src="https://github.com/user-attachments/assets/a9ea0b41-3761-4302-bccb-a3228dd77fd3" />

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/abstractintegratedmodule?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/abstractintegratedmodule)
[![PyPI version](https://img.shields.io/pypi/v/AbstractIntegratedModule.svg)](https://pypi.org/project/AbstractIntegratedModule/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10|3.11|3.12|3.13](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20ARM64-lightgrey)](#)
[![CI](https://img.shields.io/github/actions/workflow/status/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/cibuildwheel.yml?branch=main)](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/actions)
[![GitHub stars](https://img.shields.io/github/stars/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models?style=social)](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models)](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/commits)
_________________________________________________________________________________________________

### [Intro]:
AbstractIntegratedModule is Python machine learning framework that **provides an external memory for python scikit-learn library and regular ML Models (MLP, Transformer) that is already backed by *external memory* from SQLite Database to store weights as memory, each memory inside the Model is auditable, transparent, and allows user to create a different memory for the Model to learn new things, without overwriting the *previous saved, trained weights* inside the SQlite Database from different tasks**. Users can firstly train the model, and load the required weights for that specific memory name for later usage, train the current Model with another task while preserving the previous trained weights as memory inside the SQlite Database.

> [!IMPORTANT]
> This framework does not provide a standalone, new novel Deep-learning algorithms for a near-perfect continual learning behavior Model, it is a Python Framework that utilized SQlite database as a way to save Memory and provide an instruction to build a stateful continual learning memory augmented Machine learning model.
> The provided capability of continual learning does not provides the Model with "greater accuracy" than baseline Models, this framework is intented to provide consistent accuracies for Machine learning Models using external memory (SQlite database) across different tasks while continuously training using the provided samples.
>
> NOTE:
> 
> The framework provides 2 main modules, PipelineAssembly for creating external memory for scikit-learn models, and IntegratedPipeline for regular built-in models inside the framework that is already augmented with external database (see intro below).
> - This Framework requires a machine that supports Python with RAM above > 2 GB and free memory storage > 8 GB for faster continuous training on classification tasks (Does not work or perform worse in smaller more constrained Single Board Computers with lower RAM <256 MB and memory storage < 2 GB), works stable accross ARM and x86-64 architectures.
> - This Framework is made to be used for local tasks where fast continuous training can be made as a background backend process, assuming user has time to wait for training to be completed and NOT intended to be used for tasks requiring very fast decision making (in milisencond range).
> - Continuous Training requires higher RAM usage for regression tasks (Consider to batch samples to smaller samples, and feed to the Model one after another to form smaller memories).
> - All of the files provided here can be found in the main Github repository, for users who read the README in PyPi, and wanted to try out the provided Python, shell or Dockerfile scripts for tests and demo, consider visiting the official github repository:
> - link: https://github.com/Micro-Novelty/IntegratedPipeline-Specialized-Non-LLM-AI-Agent-Framework
>
> *Consider check:*
> - [MANN introduction, proofs and demo scripts](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/tree/introduction)


[![Open Issues](https://img.shields.io/github/issues-raw/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models?label=Open%20Issues)](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/issues)
![Security](https://img.shields.io/badge/security-scanned-green.svg)

__________________________________________________________________________________________________

### PipelineAssembly intro:
- PipelineAssembly is a helper module **specifically designed for providing a way to build regular scikit-learn (sklearn) Pipelines that contains sklearn models (MLP, LinearRegression,  RandomForest) where each Model parameters and weights inside the regular Pipeline is already registered to be saved into an external memory (SQLite database)**. In short, this module is a gateway to connect to the SQLite database to form stateful continual learning behavior specifically designed for sklearn models.

- Benefits:
  - Saving model parameters and arguments are cheap without quickly accumulate as storage bloat as it was converted to binary (BLOB) inside the SQLite database and JSON for simpler parameter arguments.
  - Model parameters retrieval only requires user to only pass the X, y samples and the model used, as arguments to the save_to_database() function, no constant memory strings to remember load saved parameters and weights. This provides user flexibility allowing them to continuously train their single model on other samples without creating its own specific memory name strings for each saved Model parameters.

### Architectural flow:
<img width="800" height="500" alt="Alur PipelineAssembly Empat Langkah" src="https://github.com/user-attachments/assets/0d9e1f7e-6736-40f6-ace0-69b6d876863c" />
________________________________________________________________________________________________

### Requirements:
- Python v3.11 - 3.14
- Scikit-learn version >= 1.5
- Classification or regression samples.

- Supported scikit-learn models to use PipelineAssembly:

   A. Classification models:
   - MLPClassifier,
   - RandomForestClassifier,
   - LogisticRegression,
   - SGDClassifier

   B. Regression models:
   - LinearRegression,
   - Ridge,
   - SGDRegressor,
   - TransformedTargetRegressor with regressor Ridge model,
   - TransformedTargetRegressor with regressor SGDRegressor models
     
   - > Scikit-learn models that aren't listed above are not supported to run PipelineAssembly (Future updates will guarantee).


### Quick usage:
- Example using single MLP model:
```python
# ____________ imports  _____________
from sklearn.neural_network import MLPClassifier
from AbstractIntegratedModule import PipelineAssembly
from sklearn.model_selection import train_test_split

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
# put all your mlp hyperparams you will use for training and prediction inside this (defaults) dictionary:
defaults = dict(max_iter=1000, alpha=1e-3, early_stopping=False, n_iter_no_change=20) 
# defaults dict are NOT needed for other models except MLP (remove defaults dict when using other models).

# initialize PipelineAssembly:
mod = PipelineAssembly(mlp_defaults=defaults)
model_name = "mlp" # "mlp" name is freely customizable, can be change to any name (Must be str).

# register to PipelineAssembly, pass only the Model name (instance) and model_name:
mod.register(MLPClassifier, model_name) 

# database setup:
db_path = "memory_storage.db" # path to your sqlite database.
conn = mod.init_db(db_path) # create the database and connections, pass db_path as argument.

mod.list_memories(conn) 
# utility function to list memories inside the database, pass conn as argument.

# ___________________ model setup ____________________________________
# put the MLP and its params here:
MODEL = {model_name: lambda: MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000,
                                 early_stopping=False, n_iter_no_change=20, random_state=42, verbose=True)
        } 
# NOTE:
# using this dictionary setup is a must to let PipelineAssembly do a correct model retrieval. (User can change MLPClassifier into other models the user want)
# define MLP instance and its hyperparams inside MODEL Dict, Note that the params, hyperparams and arguments used in the MLP class have the same similarity as in the previous (defaults) dictionary.
# MODEL can store many MLP class more than 1 inside the dictionary, allowing users to save as many models as possible.
# for example here we only use 1 MLP Model.
# ex: 5 separate MLP class, requires 5 separate model_name strings you need to create, and pass all the MLP classes into the MODEL dictionary with its respective model_name string for each MLP model.
# ex with other Models:
# MODEL = {model_name: lambda: LinearRegression()} 

# choose the model based on model_name string.
chosen_model = MODEL[model_name]()  # <- pass with extra ().


# ________________________ Model parameters and weights retrieval ________________________
# like= parameter is used to load the model instance saved in database.
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    # This function assembles a new Pipeline with the saved model parameters and weights.
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    # preprocess with the loaded imputer and scaler (IMPORTANT FUNCTION) after build_pipeline().
    mod.update(pipeline, X_train, y_train)

else:
    # Build entirely new Pipeline() class with the Model you want
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# user can initiate fine tuning before saving the model.

# ____________________________ Save Model parameters __________________________
# only save if saved_model is fully None.
if saved_model is None:
    # pass conn, samples, and your pipeline:
    mod.save_model(conn, X, y, pipeline)
else:
    # skip saving the model parameters if previous model parameters are loaded.
    print('[>] Saved model loaded, saving model is not needed')

```

- See in depth explanations and other usage examples using PipelineAssembly with other Models (RandomForest, LogisticRegression, etc):
  - path: [pipeline_assembly_documentation.md](split-READMEs/pipeline_assembly.md)

__________________________________________________________________________________

### [IntegratedPipeline Intro]:
- IntegratedPipeline provides specialized MLP using its own specialized Geometric Weight Encoding (AWE) that is used for Quantization-Aware-Training (QAT) for lower memory usage and faster convergence during training specifically in 3-bit quantization, specialized efficient Transformer architecture for scarce data training/prediction with alpha-based computation, specifically designed for Transformer to tolerate low samples training.
> - NOTE:
>  - Weights are reloaded using memory name that is written by users, for loading weights, users can simply reuse the same memory name that was used to train the models in a specific task, when users call load_memory(), IntegratedPipeline will automatically load all loaded memories for MLP, Transformer, and LSTM automatically, > if memory was empty, memory will not be loaded, and training is required before saving the Memory to the SQlite Database.
>  - The model will initialize an SQlite Database called "activity_log.db", users is NOT allowed to change the name of the SQlite database, this is used to create Unique 'fingerprint' for the Library.
  
- IntegratedPipeline best use-case:
  - Tabular Data Prediction: Finding patterns in structured spreadsheets or rows of numerical and categorical features.
  - Classification Tasks: Separating data into groups, such as spam detection, customer churn, or disease diagnosis/classification.
  - Regression Tasks: Predicting continuous numerical values like house prices, sensors output, sales numbers, or weather metrics.
    
- Workflow:
  *the below workflow explanation is used to explain how user can use our Framework*
  - The Framework will create 1 automatic SQlite database with a name 'activity_log.db' ('activity_log.db' name cannot be changed) for storing memory primitives such as Transformer weights blobs, and 1 user approved database used for continual learning behavior (Database name can be customizable for this part) used for loading samples, memories, and required tasks.
  - User trains the Model on task A -> using memory name 'memory-A' and save the weights on the Database, When Users switch to train the same Model on task B, change memory name to 'Memory-b', when User wants to load the same Weights that used to train the Model on task A (for prediction purpose), user can directly use memory name: 'memory-A', and the Weights used after training on task A will be loaded automatically to the Model and ready to be used for real prediction.
  
  > Note: *'model' here refers to a single instance of IntegratedPipeline model*

  Example workflow > (*this method is scalable and not restricted to one model*) :
  - ```[model initialized using 'memory-A' memory name -> train on Task A -> save weights -> change memory name to 'memory-B' -> train on task B -> save weights -> user prefer to load memory for prediction on task A -> load weights for task A -> weights for task B remains unchanged and not deleted -> ...]```

  > Note -> This method is scalable and supports multiple Models sharing the same memory name.
  > 
  > When the Model loads a memory, it first looks into the SQLite Database, and retrieve the Old X and y samples, compare its geometric complexity using Linear Centered Kernel Alignment with the current samples (mathematical formula for comparing samples with samples with flexibility), if the Geometric complexity has 95% similarity with the current samples, the memory will be loaded.

  - Training happens and needed *when* switching between tasks using different memory name (ex: from task A to task B with different memory name) *if* you have not train the Model on task B. If you already trained the Model on task A and task B (task A and B is only used for Training), training is no longer needed and you can do prediction on task C (task C must have similar shapes and lengths like task A but with different values) using memory name 'memory-A', or prediction on task D (task D must have similar shapes and lengths like task B but with different values) using memory name 'memory-B'.
    > Workflow 1 (Training) ->  ```[you want to switch from task A to task B for prediction, but you haven't train your model on task B -> train the model first on task B -> save the Weights to database -> the Model can load task B Weights for later prediction on different tasks (ex: task C with regression based samples) -> ...]```
    
    > Workflow 2 (Memory switching) ->  *(workflow 2 only apply if task A have the same correlation as task C, F, E (ex: task A and C is classification) and task B has the same correlation to task D, K, L)*
      -> ```[when you already trains the Model on both task A and B -> use memory name 'memory-A' for prediction on task C -> switch to memory name 'memory-B' if you want to do prediction on task D]```

    > NOTE = if task A is classification task -> task C, F, E **must** have the same shape as task A and is also a classification task, *if* task B is regression -> task D, K, L **must** have the same shape as task B and is also a regression task.

    - Benefit of this approach:
      - One IntegratedPipeline instance with 2 memory name can be used for predicting both classification or regression tasks *when* both tasks have the same lengths and shapes.
      - One IntegratedPipeline instance is enough to Train both classification task, and continue with regression task immediately. its weights will be saved to database everytime each Training is done.
      - approach -> ```[after training on task A and B -> model can now do prediction on task C, D, E, F, ... continuously as long as these samples have the same shapes as task A and B]```

- The frameworks Models are handled by numpy library while most >O(n2)+ heavy algorithms are accelerated using Cython, allowing the Models to be used efficiently from High-end embedded systems to regular consumed based PCs or Laptops without GPU (GPU acceleration will be considered in the future).
- The framework as a whole contain built-in automatic augmented memory handler, Secure Peer-to-Peer (Multi-Agent) coordination with security layers as an option, and explainability module based on proof from in it's internal metrics, reducing black-box condition necessary for operational reliability.
  
> Consider check our other project:
> - Claude code skill specifically for creating a Pytorch Model (MLP, Transformer, LSTM all in pytorch) that mimics AbstractIntegratedModule memory management system that Continuously learn:
>  - Branch: [View Create continual learning pytorch model skill for claude Code](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/tree/create-clm-model)
>  - Framework stress test: [View github actions for framework stress tests](https://github.com/Micro-Novelty/abstract-modules/actions)
>    - The stress test includes testing the framework using Github ARM64 and x86-64 runners. (Mac-OS runners might have issues).
>    - Check out any jobs that has "Test wheels" that's where the framework is tested against Regular samples, P2P and asynchronous processing capabilities.
>    - The asynchronous test might fail due to Github strict resource constraints, environment limits, and silent process terminations.

----------------------------------

<img width="400" height="200" alt="WhatsApp Image 2026-10-18 at 12 47 50" src="https://github.com/user-attachments/assets/57d0a356-3f42-4b84-9b0f-2da1ecd06ec1" />
<img width="400" height="200" alt="WhatsApp Image 2026-10-18 at 13 07 38" src="https://github.com/user-attachments/assets/99d0d728-09a3-44e7-adcf-8443b21da8fe" />


-----------------------------------

___________________________________________________________________________________________________________________
### Framework's Purpose
  - This framework is intended for Engineers who is early and interested in ML Engineering, in order to provide a Clearer picture of how edge AI should operate, low memory management, and how it can be made continuously learn using Pragmatic solution by using SQLite to save weights to prevent continuous catasthropic forgetting, IntegratedPipeline source code is open-sourced and can be found in our github repository, Meaning you can modify the Source code however You liked it to be, and help us grow the first Community!

________________________________________________________________________________________________________________________
### [>] Full Documentation Features
- [Go to Library short description](#library-short-description)
- [Go to Why should IntegratedPipeline?](#why-integratedpipeline)
- [Go to Requirements](#requirements)
- [Go to System-Specific-Notes](#system-specific-notes)
- [Go to Quickstart with Docker](#docker-container-application)
- [Go to Step's to use IntegratedPipeline](#library-in-depth-usage)
- [Go to Troubleshooting](#troubleshooting)
- [Go to Source code](#source-code-of-abstractintegratedmodule)
  
- Consider checking:
  - [ROADMAP.md](ROADMAP.md)
  - [SECURITY.md](SECURITY.md)
  - [Contributing.md](Contributing.md)
  - [changelog.md](changelog.md)
  - [requirements-For-Dev](utility_setups/dev_needs.txt) for contributors requirements.
  - [architecture_diagram](scripts/IntegratedPipeline_Flow.html)
  - [steps_to_use_integratedpipeline](split-READMEs/steps_to_use_integratedpipeline.md) to use IntegratedPipeline
  - Separated README contents for better understanding: [split-READMEs](split-READMEs)
  - > Library Python wheels provider repository: [Wheels provider repository)](https://github.com/Micro-Novelty/abstract-modules/releases)

____________________________________________________________________________________________________________________
### Library Short Description
- Development Stage on PyPi: [![PyPI version](https://img.shields.io/pypi/v/AbstractIntegratedModule.svg)](https://pypi.org/project/AbstractIntegratedModule/) Official Stable Release.
- Author and Maintainer: Micro-Novelty and EpsitronNet-bot.
- library Source-Code is Open-sourced with MIT License.
- Purpose: Specifically designed to provide Framework to build stateful continual learning Machine Learning Models optimized for edge devices (ARM64).
- Library installation: 
  ```bash
  pip install AbstractIntegratedModule
  python -m install AbstractIntegratedModule
  ```

### Github Link (for Visiting and cloning)
> - https://github.com/Micro-Novelty/IntegratedPipeline-Specialized-Non-LLM-AI-Agent-Framework

- The library published in PyPi includes precompiled binaries (Python wheels) for:
 - aarch64 manylinux_2_17+ architecture -> Python version 3.10, 3.11 only.
 - aarch64 musllinux_1.2+ architecture -> Python version 3.10, 3.11 only.
 - Windows 64 bit architecture (Python 3.10, 3.11, 3.12.
 - single tarball file for broad compatibilty accross different Architectures and versions compatible up to Python version 3.14.
 - Note:
   - For Linux x86-64 and Mac-OS Python Wheels can be downloaded using pip steps below.
 ____________________________________________________________________________________________________
- Library installation if you don't have aarch64 setup, you can download the correct wheel for your setup in this repository or by using pip:
  - ✨ use pip for downloading the correct wheels for your setup:
     - ```bash
       pip install abstractintegratedmodule --extra-index-url https://Micro-Novelty.github.io/abstract-modules/whl/ --break-system-packages
       # ensures proper installation by bypassing pip strict external download setup. 
       ```
       - Note: Using the above installation --extra-index method provides Python Wheels for:
       - x86_64 and aarch64 with manylinux (v. 2.17+) and musllinux (v. 1.2+) architecture.
       - macOS with aarch64 and x86_64 architecture. (v. 10.9+)
       - All of this Wheels provided in the Repository Only Provides Wheels for python with version 3.10 3.11 and 3.12.
       - This setup will automatically download the correct wheel Based on your python/pip version and OS / hardware architecture setup.

- For specific module in Rust for handling and loading Weights and Parsing JSON values with reduced memory lookup overhead.
 - Consider using this Optimization library by using:
    - ```bash
      pip install abstract-weights-core
      ```
    - Note: This Optimization would help AbstractIntegratedModule with faster JSON parsing and much more flexible database handling handled efficiently using Rust programming language.
   
> - Frameworks Documentation:
>   - The library has been thoroughly first successfully tested in multiple environments from Windows to ARM64 QEMU Based Environment. The library is now robust for local usage for toy/hobby projects.
>   - Proven Works on ARM64 Environment using Github runners, Training and Prediction works efficient on Docker ARM64 environment with QEMU, good parallelizing behavior is  guaranteed.
>   - P2P Works efficiently in ARM64 Docker + QEMU, no conflicting socket and all prediction works efficiently.
>   - AWE setup Proven Efficient on Hard-uncontrolled dataset such as Activity Recognition from the given Database.
>   - LSTM is optimized efficiently for scarce data with AWE method.
>   - Robust advanced prediction capabilities proven effective on ARM64 Using MLP + LSTM Architectures.
>   - Transformer Optimized using Cython, reduced Memory overhead and Reduce CPU Usage, With Reduced Training Time is guaranteed.
>   - Reworked Prediction and training method for User convenience in controlling the Model's capabilities and reducing black-box.
>   - Continual-learning with memory persistence now has its own Automated workflow example that handles save and load memory properly while also handles different task categories (classification and regression type).
>   - Transformer is optimized for small samples using Novel alpha-based computing:
      - > *alpha-based computing for Transformer documentation:* [introduction, proofs and demo scripts](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/tree/introduction)
>   - benchmark documentation for QAT geometric init used inside the library:
>     - [benchmark_docs](performance_logs/benchmark_docs.md)
>   - benchmark scripts for reproducibility:
>     - There are plenty of python scripts you can try in QAT_benchmark_scripts folder.
>     - [benchmark_scripts](QAT_benchmark_scripts/init_benchmark.py)

___________________________________________________________________________________________________       
<img width="1280" height="600" alt="WhatsApp Image 2026-05-27 at 07 16 32" src="https://github.com/user-attachments/assets/4b58a556-45a3-419b-96fd-9c1b76cac574" />


## Why IntegratedPipeline?
- IntegratedPipeline is a great choice for a sophisticated ML Model for the main orchestrator of a distributed MANN-Type Model working in edge-device/consumer-based machine where regular ML framework isn't a great choice for stateful continual learning behavior on edge systems. While still run efficiently on High-end Embedded systems in single-instance or as a distributed network during multi Agent cooperation.

IntegratedPipeline offers:

1. Local-Based Continual learning ML Model Orchestrator:
   - IntegratedPipeline creates its own SQLite Databases inside Your Computer once the library is executed, This database is used directly to store the AI Memory, Attention weights, predicted Output, and identified peer, all without leaving the machine, the Database will be created Automatically once you run the library, database name saved as activity_log.db.
   - Most of the underlying weights are saved as JSON, *Transformer weights is saved as Binary blobs*.

2. Stateful continual learning behavior for an edge AI:
   - different from LLM that is static and cannot improve beyond its given training condition, ML Models using IntegratedPipeline has a dynamic, flexible continuously learning behavior with conditional training algorithms that control wether training is necessary or not, built-in in the library that also has both supervised and unsupervised learning present (mainly the Models used unsupervised learning frequently), the learned input and predicted output will be stored in the database as a Memory, allowing it to recall its memory during processing and find matching known prediction given if input matched with the stored input inside the database. 
   User can control this behavior such as: 
   - Ex. pseudocode:
      - ```txt
        memory_name = 'agent1_memory'
        memory_loaded = load_memory(memory_name)
        if memory_is_loaded:
           stop_training()
        else:
           continue_training()
          ```
     > - Benefit of this approach:
     > - Allow flexible Training and model task allocation better:
     > - Deterministic behavior for Pragmatic Continual learning behavior for MANN type Models.
     
     > - Note: this continuous learning behavior is efficient since its not relying on weights saved in RAM for memory, allowing flexible and predictable behavior inside a given environment for a given amount of operational time.
     > - Tradeoff: This approach is deterministic and memory modification or removal requires Manual audit directly to the Model's SQlite database (Named activity_log.db).
   
3. Robust Specialized MLP, Transformer and LSTM Architecture with ensemble weighting architecture:
  - IntegratedPipeline usually used 1 Model for regular advanced prediction, but in some Conditions, it used 2 Different types of Deep-learning architectures stacked together for ensemble weighting decision making, and one architecture to weight their confidence and probability fairly (ensemble method) to get the final prediction for the problem it faced, Specialized MLP for Noise robustness And Specialized Transformer that used Alpha-based Computing algorithm for contextual reasoning, LSTM architecture to provides proof-of-credibility over a certain output, acting as a support mechanism rather than Main orchestrator like MLP and Transformer. The reason why those Models complement and used together:
      - Specialized MLP Provides synchronous robust classification against noise with its specialized Weight Encoder (AWE) to handle noise using eigenvalue based computing that is lightweight and efficient. This allows MLP performance to improve Even when using Quantization-Aware-Training method. 
     - Specialized Transformer provides robust synchronous advanced contextual relationships, efficient data processing using Alpha based computing, the Transformer is tuned towards to be as flexible as possible to provide dynamic projection or fixed FFN projection training with minimal head's and dimension's to reduce computational power.
      - Our framework also provides setup for kNN (k-Nearest-neighbor) augmented Transformer for Users who wants to use a much more advanced Transformer, this Transformer isn't used in the main prediction flow inside IntegratedPipeline due to it being Memory heavy to run, instead this Transformer can be used separately if You have Larger Dataset and wants A small Transformer Model that can Remember longer contexts Using HNSW (Hierarchical Navigable Small World) Architecture and apply it on edge Devices.
        - Honest Limitation: Our Transformer can still analyze Images, by receiving Input that is an Image converted into X samples, its accuracy is expected to be much lower since Analyzing images requires larger datasets -> more computation -> more memory usage.
          
      - LSTM doesn't act as a Main orchestrator, instead it Provides coherent Short-term memory for the Ensemble architecture, acting as a support mechanism to provides proof-of-credibility of a given answer from past previous context input, this allows flexible and achievable Aggreement between Transformer and MLP over a short period of time.
      - Specialized SNN helps for sensor based motion prediction, and neuromorphic computing.
      - Ensemble weighting provides the model a much more robust classification best from both worlds perspective, weighting both MLP and Transformer confidence and probability, combined with Attention quality from the transformer to get the final prediction of an input if transformer is allowed and permitted to be in use.
   

4. flexible and secure Peer-to-Peer Coordination (Multi-Agent):
   - IntegratedPipeline offers Peer to Peer communication capabilities asynchronously, Where IntegratedPipeline directly checks for other Peer presence directly to the local database present in the local computer or system (Synchronous prediction from peer previous data in the database), or externally, by using asynchronous request for initiating prediction, P2P is secured Using:
   - secure socket using user provided SSL CERT. on both client and server,
   - API key for requesting,
   - Alpha rate limiting,
   - HMAC secret key for authentication,
   - and IP validation.
   
   [NOTE] Each agent has double roles during P2P:
    >    - Server provider: the peer Agent can start a server to listen for peer client's
    >    - Connecting Agent: the peer Agent which happens to connect to other peer that has or have opened and provided a server listener to act as a receiver.

5. Cross-Session memory availability:
   - IntegratedPipeline offers share-able Memory capability, included capability below:
     - Exportable memory: this allows a flexible memory saving for later use, such as cross transfer memory between model, the memory is saved as .json file after exporting.
     - Importable Memory: allowing to import memory from the exported .json file directly for the model to use.
     - syncing with other model: socket-based communication to export memory to other external machine.
      > - [NOTE] : socket Syncing is unsecure witout additional security layer wrapped, For a safer syncing, directly transfer the .json file memory to the target machine via other ways such as manual send.
      > - list sessions: listing available sessions using model's memory name.

[>] With its Specialized MLP (using AWE Encoder) and optimized Transformer module with optimized Embedding, IntegratedPipeline behavior can directly improve 
overtime, including in ambiguous data, using Weighted Confidence assembling from both specialized MLP and Transformer for better reliability during training and 
prediction over Unpredictable environments, such as:

> [>] User data : user data is often messy and ambiguous, Specialized MLP with AWE will do the job for shaping and calibrating the necessary Weight to complement for the Ambiguous pattern, AWE MLP is proven to help in Quantization-Aware-Training in MLP that helps reduce Memory usage -> proven in synthetic Environment such as scikit-learn Make-Classification scarce and Noisy Input robustness during generalization test. making it a great fit for messy, Scarce data.

> [>] Small Datasets : we often don't have enough Dataset to train a Transformer Model, thats Why IntegratedPipeline Offers a Highly optimized Transformer that supports scarce dataset processing, using Alpha-Based computing as a Warm-up for training, it provides a direct Boost for the transformer to be efficient during training in scarce-data Environment.

> [>] Non-Representative data (Undersampled) : IntegratedPipeline Support's ambiguous data that comes from file with format such as CSV format to extract title's and label's necessary to create automatic dataset for Later use in training, making it optimized for specific task's and easier dataset creation with lower overfitting rate for reliability.

- Consider check:
> - Introduction to MANN Models, Transformer and LSTM,
> - Proofs of library performance,
> - Video documentation and P2P demo,
> - Alpha based documentation for Transformer,
> - Main Architectures for the entire library,
> - Branch: [introduction, proofs and demo scripts](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/tree/introduction)

_____________________________________________________________________________________________________________
[>] Architectural-Overview

<img width="1600" height="859" alt="Gemini_Generated_Image_nlxggenlxggenlxg" src="https://github.com/user-attachments/assets/21cb2e3a-a801-449b-a621-974b1ea097fe" />
_____________________________________________________________________________________________________________

- [>] Contextual meaning:
  - Sequence encoding is a machine learning technique that transforms a sequential input (like text, time-series data, or audio) into a compact, fixed-length numerical vector, often called a context vector
  - HashingVectorizer is a text feature extraction tool in scikit-learn that converts a collection of text documents into a numerical sparse matrix. It uses the hashing trick (applying a hash function like Murmurhash3 to map token strings directly to feature indices) rather than building and storing an explicit vocabulary dictionary.
  - Explainability provides deeper transparency of why a model thought about a detail by showing its internal metrics like attention quality, from distributed peer memory or Ensemble prediction result's.


____________________________________________________________________________________________________________________
## Requirements
> Requirements for installation markdown file can be downloaded here: [installation_guides](Installation.md)
________________________________________________
**Installation:**
- Python version: Python 3.10 -> Python 3.13.
- pip install for Quick install:
- ```bash
  pip install AbstractIntegratedModule # or
  python -m pip install AbstractIntegratedModule
  ``` 
- NOTE: for Mac-OS or Linux x86-64 Users, consider downloading the correct python wheel for your setup using this command:
   - ```bash
     pip install abstractintegratedmodule --extra-index-url https://Micro-Novelty.github.io/abstract-modules/whl/ --break-system-packages
     ```
     Note: using this installation method grants you an up-to-date AbstractIntegratedModule library specifically for Mac-OS and Linux x86-64 users.

**Requirements for IntegratedPipeline:**
- X and y samples or test titles dataset and rules samples for Training and Prediction (see Library in depth usage instructions below).
  - Test titles dataset and rules example can be seen in [main](utility_setups/example_dataset.txt)

- for labels assignation used for Training and prediction on Classification task only:
 - .txt file that contains labels used for training and prediction in csv format, example will be provided below.
 - [Go to Step's to use IntegratedPipeline](#steps-for-library-in-depth-usage)
 - Note:
   - Regression sample will have its own custom separate prediction Config.
   - Example .txt file for classification task with csv format: [ManualsTraining](ManualsTraining.txt)

- P2P requirements:
  - Two different ports and IPs in two different Machines.
  - json file for peer IP lists (this will allow 2 different peers to connect): [example_peers_list](utility_setups/peer_ip_lists.json)
    
[OPTIONAL INSTALLATION METHOD]:
- This installation method is needed for users who don't have pip Installed:
> - [OPTIONAL] For using AbstractIntegratedModule Binaries:
>  - (Optional) Download AbstractIntegratedModule Compiled Binary file extension manually in the repository for Users who can't use pip install (Choose one minimal, specified for your needs):
>    - AbstractOptimizedModules for Optimizing Transformer using Cython (Optional)
>    - AbstractIntegratedModule (Main library)
>     - Compiled Binaries can be downloaded from release section in the Main repo or You can use this link:
>       - Release section: https://github.com/Micro-Novelty/IntegratedPipeline-Specialized-Non-LLM-AI-Agent-Framework/releases
>       - Supported OS: Mac-Os, linux x86-64 and Windows, bundled in zip folders.
>   - (Optional) Install AbstractIntegratedModule Compiled binaries from release section:
>   - (Optional) Libraries needed if pip is not installed (For using Compiled binary, not python wheels):
>     - aiohttp
>     - scikit-learn
>     - numpy
>     - psutil
>     - pandas
>     - cryptography
_______________________________________________________________________________________________________________________
### Requirements for Docker container
- Dockerfile (For Container assembler) 
- Python scripts (Such as main.py for Dockerfile usage).
- entrypoint.sh (for smart entry point for Dockerfile container usage).
  
## System-Specific Notes
1. Windows:
   - Requires Visual C++ Build Tools for compatibility
   - Use PowerShell or CMD (not WSL bash for best results)
     
2. Linux:
   - Ensure gcc and build-essential are installed
   - Different distributions may require different package managers
     
3. ARM64 - Raspberry Pi
   - Installation may take 30+ minutes due to ARM architecture
   - Monitor system resources during installation
   - Consider using faster storage (USB SSD) for better performance

## Docker Container Application
0. See [Docker_installation_Section](docker-setups/Docker_installation_Section.md) for an in-depth explanation, or [Quick_Docker_start](docker-setups/Quick_Docker_start.sh) for a quick start.
   - Note Consider checking:
     - [Dockerfile](docker-setups/Dockerfile) contains all the instructions need to assemble a Docker container.
     - [start.sh](docker-setups/start.sh) for Quick single agent start in Docker container.
     - [entrypoint.sh](docker-setups/entrypoint.sh) for a Smart entrypoint used in Dockerfile (Must be downloaded too along with Dockerfile and put in the same folder with Dockerfile after its downloaded)
     - [start-multi-agent-cluster.sh](P2P_Setups/start-multi-agent-cluster.sh) for Multi-agent cluster start in Docker container, What it does:
       - Starts a multi-agent Docker cluster — runs docker-compose up -d in detached mode (background), scaling the agent-client service to 5 simultaneous instances, alongside whatever server is defined in the docker-compose.yml.
       - Tails the logs — runs docker-compose logs -f which streams live logs from all containers (server + all 5 clients) to your terminal until you hit Ctrl+C.
     - [main.py](main.py) for executing a python script in the Docker container that used main.py, like in this code:
        - ```bash
          docker run -it -v $(pwd):/app/data integrated-pipeline:latest python /app/data/main.py
          ```
     - To use a [.dockerignore](docker-setups/.dockerignore) file, place it in your build context directory (the same location as your Dockerfile) to specify which files and folders should be excluded when building your image.
     - [.env](.env) is used for environment setup in [entrypoint.sh](docker-setups/entrypoint.sh), this file must be in the same folder with Dockerfile and entrypoint.sh after its downloaded.

1. Build Image:
   - Clone repository:
   - ```bash
     git clone https://github.com/Micro-Novelty/IntegratedPipeline-Continous-Learning-AI-Agent-library-framework.git
     cd IntegratedPipeline-Continous-Learning-AI-Agent-library-framework
     ```
   - Download:
   - [Dockerfile](docker-setups/Dockerfile),
   - [entrypoint.sh](docker-setups/entrypoint.sh)
   - [.env](docker-setups/.env)
   - In the code or release section.
     
     - If the downloaded Dockerfile or .dockerignore or .env has .txt extension, remove the extension:
     - ```bash
       # remove .txt extension
       mv Dockerfile.txt Dockerfile
       mv env.txt .env
       mv dockerignore.txt .dockerignore
       ```
   - Navigate to the folder: Use the cd command to enter the directory containing the Dockerfile and entrypoint.sh file.
   - ```
     cd /path/to/your/folder
     ```   
   - build image:
   - ```bash
     sudo docker build -t integrated-agent.
     ```
2. Download library dependencies for binaries usage:
   > - [Optional]: Required libraries (when using binary, not python wheel provided in the library):
   > - Numpy
   > - Scikit-learn
   > - pandas
   > - aiohttp
   > - psutil
   > - Cryptography
     
4. Run IntegratedPipeline in a Container:
    - Install AbstractIntegratedModule via PIP or Compiled binaries:
    - ```bash
      pip install AbstractIntegratedModule # or
      python -m pip install AbstractIntegratedModule
      ```
      
    - ```bash
      docker run -it --name ai-agent integrated-agent:latest python
      ```
   - In python shell:
       - ```
         from AbstractIntegratedModule import IntegratedPipeline, PipelinePredictionManager
         model = IntegratedPipeline('agent_memory')
         print("✓ IntegratedPipeline initialized successfully!")
         ```
         
5. Run script:
   ```bash
   # Mount your local directory and run a script
   docker run -it -v $(pwd)/data:/app/data integrated-agent:latest python main.py # main.py could be replaced
   ```
     
6. For Single Agent and Multi-Agent P2P:
   [=] Single agent:
   ```bash
   # Build image
   docker build -t integrated-agent:latest .

   # Run single agent
   docker run -it -v $(pwd)/data:/app/data integrated-agent:latest python
   ```
   
   [=] Multi agent P2P (Consider docker-compose) :
   - Note: Use the provided [docker-compose.yml](docker-setups/docker-compose.yml) for Quick multi-agent.
   - Navigate to the folder: Use the cd command to enter the directory containing the docker-compose.yml file.
   - ```
     cd /path/to/your/folder
     ```
   - run this command to run docker-compose.yml:
   - ```bash
     # Start multiple agents
     docker-compose up -d

     # View logs
     docker-compose logs -f

     # Stop all agents
     docker-compose down
     ```
   

## Source code of AbstractIntegratedModule 
- Note: The source code is provided in the repository.
- [=] Full Monolithic extensively-documented source code (12K+ Lines): [AbstractIntegratedModule.py](src/AbstractIntegratedModule.py)
- [=] Separated Modules of AbstractIntegratedModule With proper Documentation: [separated_module](separated_module)
- [=] up-to-date Source code: [AbstractIntegratedModule.pyx](src/AbstractIntegratedModule.pyx) and [AbstractOptimizedModules.pyx](src/AbstractOptimizedModules.pyx) files for independent compilation or direct compiling on real ARM64 device or if you want to see the up-to-date, undocumented version of AbstractIntegratedModule library.
- [lib.rs](rust_optimization_setups/lib.rs) that contains Rust optimization for Models weight handling.
> - [~] Note:
>   - The source code is open and Free to anyone who:
>   - Use it: Run the software for any personal, academic, or commercial purpose.
>   - Modify it: Change the source code to fit their needs.
>   - Distribute it: Share the original or modified code with others.
>   - Commercialize it: Package, brand, and sell the software for profit.

______________________________________________________________________________________________________________________
## library in-depth Usage
> - *Steps to use IntegratedPipeline Markdown file can be downloaded here:* [Download steps to use IntegratedPipeline markdown file](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/blob/main/split-READMEs/steps_to_use_integratedpipeline.md)

0. Download via PIP:
   - Clone repository first:
     ```bash
      # Clone immediately for Windows and x86_64 only without prerequisites          
      git clone https://github.com/Micro-Novelty/IntegratedPipeline-Continous-Learning-AI-Agent-library-framework.git
      cd IntegratedPipeline-Continous-Learning-AI-Agent-library-framework     
      ```

   - Install the library via pip:
     ```bash
     pip install AbstractIntegratedModule #or
     python -m pip install AbstractIntegratedModule
     ```

1. Clone repository:

 - ```
   # prerequisites (for Raspberry pi OS Only)
   # Update system
   sudo apt-get update
   sudo apt-get upgrade -y

   # Install Python 3.x and development tools
   # Version 3.x means you can install python 3.10 to 3.13 only,
   # choose one version specified for your needs (3.10 or 3.11 or 3.12 ...).
   sudo apt-get install python3.x python3.x-dev python3.x-venv -y

   # Install additional build tools
   sudo apt-get install build-essential libatlas-base-dev libjasper-dev -y

   # Clone immediately for Windows and x86_64 only without prerequisites          
   git clone https://github.com/Micro-Novelty/IntegratedPipeline-Continous-Learning-AI-Agent-library-framework.git
   cd IntegratedPipeline-Continous-Learning-AI-Agent-library-framework     
   ```   
 2. Install System Dependencies (for x86_64 installation):
    ```
    # Ubuntu/Debian
    # example with Version 3.10:
    sudo apt-get update
    sudo apt-get install python3.10 python3.10-dev python3.10-venv

    # CentOS/RHEL
    sudo yum install python310 python310-devel

    # Fedora
    sudo dnf install python3.10 python3.10-devel
    ```
    
 3. Create a virtual environment:
     - ```
       # Create virtual environment (windows)
       # example with python 3.10
       python -m venv venv
       # Activate virtual environment
       venv\Scripts\activate
       
       # Create virtual environment (x86_64) (ARM64 / raspberry pi)
       python3.10 -m venv venv
       # Activate virtual environment
       source venv/bin/activate
       ```
         
   
 4. Verify Installation:
    - ```
      python -c "from AbstractIntegratedModule import IntegratedPipeline; print('✓ Installation successful!')"
      ```
      
 5. Run main.py for quick test of successful imports:
    - Download main.py in our repository code section: [main.py](main.py)
    - ```
      # run this for quick import test.
      python main.py
      ```
           
         
     
3. Create CSV file that contains training labels and titles:
   - (OPTIONAL, for training and prediction on classification tasks only. Regression sample will have its own custom prediction config):
   -  Example format:
      ```txt
      window_title,label
      "Thesis.docx",focused_work
      "Microsoft Excel",work
      "YouTube -> Google Chrome",distracted
      "Slack",communication
      "VSCode", focused_work
      "netflix.com -> Google Chrome",break
      "Outlook",work
      "System Settings",system designing
      "GitHub",creating-and-editing-repo
      "README.md -> VS Code",focused_work
      "Amazon.com -> Chrome",personal-work
      ```
      Note = window_title is target_title and label is target_label, check step below to use it.
      ### NOTE:
      - There must be no space between ',' and words to prevent missing labels during label_map extraction.


4. A. Use IntegratedPipeline as in this example:
   -  ### [CLASSIFICATION TASK ONLY] :
   ```python
   from AbstractIntegratedModule import IntegratedPipeline
   from AbstractIntegratedModule import PipelinePredictionManager
   import numpy as np

   # SETUP BLOCK.
   # NOTE:
   # if you want the Model to continuously learn from every input, Consider changing the memory name to match the exact input where the Model has been trained on that specific input, This allows Flexibility while making the Model deterministic in behavior.
   memory_name = 'agent_memory'
   # example: 
   # if model is trained in Input B, change memory name to 'sec_agent_memory', or whatever memory name you want.
   
   cert_file = <your_cert_file_dir> # your .crt file
   key_file = <your_key_file_dir> # your .key file

   # SSL Setup for users who used Lets encrypt / Public CA cert:
   # Server context
   server_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
   server_ctx.load_cert_chain('your_server.crt', 'your_server.key') # No load_verify_locations needed — OS trust store handles public CA
   
   # Client context  
   client_ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
   client_ctx.load_cert_chain('your_client.crt', 'your_client.key') # no load_verify_locations — OS trust store handles it

   # for enterprise and internal CA:
   '''
   server_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
   server_ctx.load_cert_chain('their.crt', 'their.key')
   server_ctx.load_verify_locations('company_ca.crt')  # internal CA not in OS store
   server_ctx.verify_mode   = ssl.CERT_REQUIRED
   server_ctx.check_hostname = False
   
   client_ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
   client_ctx.load_cert_chain('their.crt', 'their.key')
   client_ctx.load_verify_locations('company_ca.crt')
   client_ctx.verify_mode   = ssl.CERT_REQUIRED
   client_ctx.check_hostname = False
   ''' # uncomment to use

   # Note: The Above setup is Important for Users who wants to do Secure P2P In deployment case, for local P2P the above setup is optional and automatic self-signed CERT will be used for local-device P2P.


   main_model = IntegratedPipeline(
      memory_name=memory_name,  # memory name for the AI you already initialized
      use_async=True, # local asynchronous prediction is permitted, if not PipelineAsyncManager wont start asynchronous prediction.
      agent_port=5001, # this port is used to set AgentDistributedInference server (optional)
      ssl_cert_file=cert_file, ssl_key_file=key_file,# provide your cert_file path or key_file path (optional)
      ssl_context=server_ctx, # used by the Agent server. (optional)
      client_ssl_context=client_ctx # used by the client. (optional)
      ) 

   main_prediction = PipelinePredictionManager(
      main_model, # your initialized pipeline
      label_csv='example_manual_training.txt', 
      # your filename that contains the .txt file and contains the CSV format.
      # the Agent will automatically searched the nearby folder like: downloads, data, and desktop folder.
      target_title='window_title', label='label')

   # example_manual_training is a .txt file that contain csv format like above example.

   # rules will be used to create automatic dataset for IntegratedPipeline.
   example_rules = [
                        # === WORK / PRODUCTIVITY ===
                        (r'code|programming|develop|debug|compile|script', 'focused_work'),
                        (r'vscode|visual_studio|ide|terminal|shell', 'focused_work'),
                        (r'notion|evernote|onenote|notes|todo|task', 'productive'),
                        (r'slack|teams|discord|zoom|meeting|call', 'communication'),
                        (r'email|gmail|outlook|inbox|mail', 'communication'),
                        
                        # === ENTERTAINMENT ===
                        (r'youtube|netflix|twitch|stream|video', 'entertainment'),
                        (r'music|spotify|soundcloud|audio|player', 'entertainment'),
                        (r'game|gaming|steam|epic|play', 'gaming'),
                        (r'facebook|instagram|tiktok|social|post', 'social_media'),
                        
                        # === BROWSING ===
                        (r'chrome|firefox|edge|safari|browser', 'browsing'),
                        (r'google|search|wiki|wiki|article', 'information'),
                        (r'stackoverflow|github|docs|documentation', 'research'),

                        # more rules
                    ]
   
   # Samples:
   X = None # <your_x_samples>
   y = None # <your_y_samples>


   # activate explainability capability to explain uncertainty:
   main_model.show_explainability_details = True
   main_model.distribution.predict_manager = main_prediction # set PipelinePredictionManager to AgentDistributedInference for asynchronous prediction later (Very important for asynchronous prediction)
   # main_model.use_transformer = True if you want to use transformer, this will notify all modules that used advanced_prediction_method will initiate prediction with both transformer and MLP.

   # set IntegratedPipeline Penalty rate when it output wrong answer:
   main_model.error_decay = 0.75
   # error_rate > 0.5 means old errors fade quickly — a class that was wrong 3 predictions ago matters less than one wrong just now, making the model less likely to output repetitive wrong answer.
   # this a flexible tunable-knob for the model judgement regarding wrong answer, this will propagate through prediction layers to inform about the model repetitive answer and calibrate it immediately.
   
   main_model.autonomous = True
   # Autonomous mode makes the Model autonomous to prevent any EOF Error during Github CI workflow usage, or etc, this will prevent the Model from requesting input from you. 

   # NOTE:
   # (OPTIONAL) You can also define your own QuantConfig for quantization-aware training (QAT), 
   # this is useful for reducing the model size and improving inference speed, 
   # especially for deployment on edge devices.
   qcfg = QuantConfig(enabled=True, w_bits=7, a_bits=7)

   # Set up the main model with the specified configurations you wants, this will override the default configurations of the IntegratedPipeline, 
   # you can change the parameters to suit your dataset and requirements.
   # tf -> Transformer, lr -> learning rate.
   main_model.model_setup(mlp_train_epochs=1000, tf_train_epochs=10, tf_lr=0.1, mlp_lr=0.5,
                        lstm_train_epochs=50, lstm_lr=5e-1, lstm_hidden_dim=64, tf_heads=4, tf_d_model=32,
                        error_decay=0.75)
   
   # test samples with more sophisticated rules and more complex titles for prediction
   # (title, intent)
   test_titles = [
    ("Opening Thesis.docx", "slight_work"),
    ("Watching YouTube and Google Chrome", "distracted"),
    ("Watching Slack", "communication"),
    ("Programming in Visual Studio Code", "focused_work"),
    ("Watching netflix.com - Chrome", "break"),
   # more titles 
    ]  

   # Load label_map from your .txt file for Training and Prediction (Important)      
   titles, _, label_map = main_prediction.load_labels_from_csv(
      <your_filename.>,  # the name of your .txt file with CSV format.
      <target_title>, <target_label>)

   # NOTE:
   # INITIALIZATION BLOCK: This is where you initialize the MLP, Transformer, and LSTM models with the specified configurations you want.

   # MLP Initialization: This is where you initialize the MLP model with the specified configurations you want.
   # titles: the titles you want to use for training and prediction, in this case we use None (Optional).
   # rules: the rules you want to use for training and prediction, in this case we use None (Optional).
   # label_map: the label map you want to use for training and prediction, in this case we use the label_map we created earlier.
   # input_dim: the input dimension you want to use for creating MLP Dense layers, in this case we use the input_dim we created earlier (can be set to None if task is classification, or you can set input_dim=X.shape[-1]).
   # output_dim: the output dimension you want to use for creating MLP Dense layers, in this case we use the num_classes we created earlier(can be set to None if your task is classification, if regression you must pass the output dim (ex: output_dim=num_classes))
   # hidden_layers: the hidden layers you want to use for creating MLP Dense layers, The layers are free to change to how much you want. (changeable).
   # use_qat: whether to use quantization-aware training (QAT) or not, in this case we use True (can be set to False).
   # qcfg: the quantization configuration you want to use for QAT, in this case we use the qcfg we created earlier (can be set to None).

   # NOTE: input_dim and output dim can be set to None if your samples are only titles, rules and label_map, but you can still set your hidden_layers however you want.
   main_model.initialize_mlp_model(titles=titles, rules=rules, label_map=label_map, input_dim=None, output_dim=None, hidden_layers=[26, 64, 85], use_qat=True, qcfg=qcfg)

   # Transformer Initialization: This is where you initialize the Transformer model with the specified configurations you want.
   # vocab_size: the vocabulary size you want to use for the Transformer, set vocab_size to 1 if your task is regression, set to your own vocab size / set to None if your goal is classification (if set to None, this function below will automatically determine your vocab size from the given test_titles).
   # num_classes: the number of classes you want to use for creating Transformer weights, in this case we use the num_classes we created earlier.
   # d_model: the total dimension for creating Transformer layers, this layer is crucial for the Models learning capacity, in this case we use 128 (changeable).
   # n_heads: the number of attention heads you want to use for creating Transformer layers, in this case we use 4 (Lower head means less computational power and complexity) (changeable).
   # n_features: the number/length of features you have, if your task is classification, n_features MUST be None, if your task is regression, you MUST need to use the len(feature_cols) of your dataset and pass it as n_features=len(feature_cols) here.
   # attn_dropout: the dropout rate you want to use for the Transformer layers, in this case we use 0.1 (changeable).
   # ffn_dropout: the dropout rate you want to use for the Transformer feed-forward network, in this case we use 0.05 (changeable).
   # weight_decay: the weight decay you want to use for the Transformer layers, in this case we use 1e-4 for smaller and more deterministic decay (changeableand useful for testing the model capability).
   # task: the task you want to use for the Transformer model, set to 'regression' for regression task, or "classification" for classification task (changeable).
   main_model.initialize_transformer_model(titles=test_titles, rules=rules, label_map=label_map, vocab_size=None, num_classes=None, d_model=128, n_heads=4, n_features=None,
   attn_dropout=0.1, ffn_dropout=0.05, weight_decay=1e-4, task='classification')

   # LSTM Initialization: This is where you initialize the LSTM model with the specified configurations you want.
   # input_size: the input size you want to use for creating LSTM layers, in this case we use 1 (changeable and flexible, meaning you can set to whatever input size you need).
   # hidden_size: the hidden size you want to use for creating LSTM layers, in this case we use 32 (changeable and flexible, meaning you can set to whatever hidden size you need).
   # output_size: the output size you want to use for creating LSTM layers, in this case we use 1 (changeable and flexible, meaning you can set to whatever output size you need).
   # dropout_rate: the dropout rate you want to use for the LSTM layers, in this case we use 0.1 (changeable and flexible, meaning you can set to whatever dropout rate you need).
   # seed: the random seed you want to use for the LSTM layers, in this case we use 42 (changeable and flexible, meaning you can set to whatever seed you need).
   main_model.initialize_lstm_model(input_size=1, hidden_size=32, output_size=1, dropout_rate=0.1, seed=42)


   # Memory Loading Block: This is where you load the model memory if you have previously saved it, this will allow you to continue training or prediction from where you left off.
   # This function will automatically adds the loaded weights to the current model, so you can continue training or prediction without losing any progress.
   memory_loaded, lstm_weights, transformer_weights, mlp_weights, = main_model.load_model_memory()

   # TRAINING BLOCK: This is where you train the MLP, Transformer, and LSTM models with the specified configurations you want.

   # MLP Training: This is where you train the MLP model with the specified configurations you want.
   # titles and rules are optional, you can set them to None if you don't want to use them for training, but label_map must NOT be None.
   # X and y are the training samples you want to use for training the MLP model, in this case we use the X and y we created earlier.
   # pass your task, train_epochs however you like.
   # momentum: the momentum you want to use for the MLP optimizer, higher momentum leads to faster convergence/better learning, in this case we use 0.75 (changeable).
   # learning rate (lr): the learning rate you want to use for the MLP optimizer, higher learning rate leads to faster convergence/better learning, in this case we use 0.5 (changeable).

   # EXAMPLE WORKFLOW:
   # Train when weight memory is not loaded (fresh start)
   if not memory_loaded:
      main_model.train_mlp_model(titles=test_titles, rules=rules, label_map=label_map, X=X, y=y, task='classification', train_epochs=500, momentum=0.9, lr=0.01)

      # Transformer Training: This is where you train the Transformer model with the specified configurations you want.
      # titles and rules are optional, you can set them to None if you don't want to use them for training, but label_map must NOT be None.
      # X and y are the training samples you want to use for training the Transformer model, in this case we use the X and y we created earlier.
      # pass your task, train_epochs however you like.
      # mode: the training mode you want to use for the Transformer model : 
         # in this case we use 'dynamic_backward': use dynamic_backward for training if you have large samples,
         # use 'fixed_backward' for training if you have small samples (such as only titles and rules are present, or very small length of X samples (ex: <100)),
      # batch_size: the batch size you want to use for the Transformer training, in this case we use 2 (changeable, based on how many batch you want, smaller batch means more memory usage).
      # learning rate (lr): the learning rate you want to use for the Transformer optimizer, higher learning rate leads to faster convergence/better learning, in this case we use 0.5 (changeable).
      main_model.train_transformer(titles=test_titles, rules=rules, label_map=label_map, X=X, y=y,  task='classification', d_model=128, train_epochs=10, 
         mode='fixed_backward', lr=0.5, batch_size=2)

      # LSTM Training: This is where you train the LSTM model with the specified configurations you want.
      # titles and rules are optional, you can set them to None if you don't want to use them for training, but label_map must NOT be None.
      # raw_X and raw_Y are the training samples you want to use for training the LSTM model, in this case we use the X and y we created earlier.
      # n_display: display what the LSTM previously thoughts about each sample after training, this will inform the LSTM uncertainty, intervals.
      # n_train: the percentage of training samples you want to use for training the LSTM model, in this case we use 0.8 or 80% of Training samples is used (changeable).
      main_model.train_lstm(titles=test_titles, rules=rules, label_map=label_map, raw_X=X, raw_Y=y, n_train=0.8, n_display=5, train_epochs=10, lr=0.1)
   else:
      print('[>] memory is loaded, skipping Training...)')
            

   # NOTE:
   # PREDICTION BLOCK:
   # the below section called advanced_prediction_method(...) is a prediction method that will output a single answer based from numerous predictions and how frequent it was predicted by a single model (This is called majority-based answer choosing method), it will output a single answer from the label_map you have given as its final prediction.
   # meaning advanced_prediction method is only used to predict an answer based on the given label_map and only output a single answer, the entire predictions the model has made was saved in 'results' variable below, so you can see how the model predicts each batch of the given sample.
   # titles and rules are optional, label map must not be None, but both label_map, X, y, titles and rules cannot be all empty.
   # Use case: - classification and both regression problems that requires a model to only output a single answer.
   # top_k : meaning, the model will only prints 3 labels it has predicted in the terminal (This will be used when titles and rules is not None, otherwise this argument will not be used.)
   # batch_size : the batch size you want to use for the prediction, in this case we use 2 (changeable, based on how many batch you want, smaller batch means more memory usage).
   results, chosen_label, confidence = main_prediction.advanced_prediction_method(
      titles=test_titles, label_map=label_map, rules=rules, # titles and rules can be set to None (Optional samples), but label_map must NOT be None.
         X=X, y=y, # you could create your own X and y samples and put it here (Optional, y sample must already be one hot encoded first).
         top_k=3, batch_size=2)

   # Important Note: If you set titles and rules to None, you must provide X and y samples for prediction, otherwise the models cant predict anything.
   # batch size=2 is needed during transformer training for batching, if you have larger samples consider using batch_size > 8, for medium amount of samples (>10 -> <50 samples) consider using 2 or 4 batch_size.
   # the returned 'results' here returns all the predicted labels over each batch inside the given sample, so you can get the full picture of How the models predicts label over each batch in X sample.

   # save Weights as a memory when previous memory isn't present to the SQLite database, this will allow you to load the model memory later for further prediction.
   # model_type must be 'Pipeline'.
   if not memory_loaded:
      main_model.save_weights(memory_name, model_type='Pipeline') 


   # SIMULATION BLOCK (OPTIONAL):
   # This function below allows you to create A continuous Training simulations using K-fold split to evaluate MLP Training performance using your provided X and Y samples, This function helps to diagnose if Your samples are appropriate for MLP and make It generalize instead of severely Overfitting.
   # This function will create a fresh instance of MLP every k-amount you have set (the k=5), and also prints a Confusion matrix that helps diagnose Your MLP Training Accuracy Performance.
   # This function is great to help you diagnose Further degradation of MLP performance and also Its consistency, And also helps validate our AWE Method at how well it makes MLP Training performance Consistent Accross different Seeds for better Reliability performance.
   main_model.evaluate_mlp_performance(X, y, label_map, k=5, seed=42)

   # (OPTIONAL):
   # This setup below would allow you to save the Accurate answer (if the model guessed a specific problem correct) directly to the database,
   # without initiating prediction over the sample repeatedly.
   input_ids = main_model.model2.cache['input_ids'] # input indices the transformer used as input (model2 is Transformer).
   index = results.get('index') # predicted index where the Model have chosen the label.
   confidence = results.get('confidence') # the model confidence over the predicted Output from advanced prediction method.
   main_model.accurate_cache_lookup.add_verified(X, input_ids, chosen_label, confidence, index,
                     source='Correctly-Answered') # You can modify the the source with "Answered-Correctly" (fit to your needs)
   
   # ... more features you can add
   ```

   - ### [REGRESSION TASK ONLY] :
   ```python

   # Here we used a dataset specifically predicting how much Electricity is used (You can see and inspect this .csv in kagglehub):
   # the dataset MUST be in .csv format like in example below, The Framework doesnt accept .txt, or any other format (Safety restriction to avoid Data Scraping):

   # Load dataset (Change to Your own dataset here, just make sure to change the column names and features accordingly)
   df = pd.read_csv("PJME_hourly.csv", parse_dates=["Datetime"], index_col="Datetime")
   df = df.sort_index() #s sort index
   daily = df.resample("D").sum()


   # calender features (day of week, month, is weekend) (suit to what your dataset actually has)
   daily["dayofweek"] = daily.index.dayofweek     # 0=Monday, 6=Sunday
   daily["month"] = daily.index.month
   daily["is_weekend"] = (daily.index.dayofweek >= 5).astype(int)

   # lag features (in days, not hours) (suit to what your dataset actually has)
   daily["lag_1"] = daily["PJME_MW"].shift(1)      # yesterday (lag_1 will be used in feature_cols)
   daily["lag_7"] = daily["PJME_MW"].shift(7)      # last week (same day) (lag_7 will be used in feature_cols)
   daily["lag_14"] = daily["PJME_MW"].shift(14)    # 2 weeks ago (lag_14 will be used in feature_cols)

   # Rolling statistics (suit to what your dataset actually has)
   daily["rolling_mean_7"] = daily["PJME_MW"].rolling(7).mean() # (rolling_mean_7 will be used in feature_cols)
   daily["rolling_std_7"] = daily["PJME_MW"].rolling(7).std()   # (rolling_std_7 will be used in feature_cols)

   # delete the first row that contains NaN values due to lag and rolling calculations
   daily = daily.dropna()

   # Feature columns: a set of list thatcontains the features you want to use for training and prediction, 
   # you can add or remove features based on your own dataset and requirements.
   # so change this list to suit your dataset and requirements, but make sure the features you choose are actually present in your dataset.
   feature_cols = ["PJME_MW", "dayofweek", "month", "is_weekend",
                  "lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_std_7"]
   # example of other feature_cols:
   # ["Global_active_power", "Global_reactive_power", "Voltage",
               #    "Global_intensity", "Sub_metering_1", "Sub_metering_2",
               #   "Sub_metering_3", "dow_sin", "dow_cos"]
   # feature_cols = ["daily_sales", "is_promo", "is_holiday", "dow_sin", "dow_cos",
                  #  "lag_7", "lag_14", "rolling_mean_7"]

   main_model = IntegratedPipeline(
   memory_name=memory_name,  # memory name for the AI you already initialized
   use_async=True, # local asynchronous prediction is permitted, if not PipelineAsyncManager wont start asynchronous prediction.
   agent_port=5001, # this port is used to set AgentDistributedInference server (optional)
   ssl_cert_file=None, ssl_key_file=None,# provide your cert_file path or key_file path (optional)
   ssl_context=None, # used by the Agent server. (optional)
   client_ssl_context=None # used by the client. (optional)
   ) 


   main_prediction = PipelinePredictionManager(
      main_model, # your initialized pipeline
      label_csv='energy_training.txt', 
      # your filename that contains the csv and contains the CSV format.
      # the Agent will automatically searched the nearby folder like: downloads, data, and desktop folder.
      target_title='window_title', label='label')

   # Prepare dataset using prepare_dataset() method, this will create the X and y samples for training and prediction.
   # argument description: 
   # daily: the dataset you want to use for training and prediction, in this case we use the daily dataset/dataframe we created earlier.
   # feature_cols: the list of features you want to use for training and prediction, in this case we use the feature_cols list we created earlier.
   # target_col_name: the name of the target column you want to predict, in this case we use "PJME_MW" as the target column.
   # window_size: the number of past days you want to use for training and prediction, in this case we use 30 days.
   # horizon: the number of days you want to predict into the future, in this case we use 5 days.
   X, y, config = main_prediction.prepare_dataset(daily, feature_cols, target_col_name="PJME_MW",
                                       window_size=30, horizon=5)
   # NOTE:
   # the total horizon must match the total labels you have in your label_map, if your label_map is 5, you need to set the horizon=5.

   # activate explainability capability to explain uncertainty:
   main_model.show_explainability_details = True
   main_model.distribution.predict_manager = main_prediction # set PipelinePredictionManager to AgentDistributedInference for asynchronous prediction later (Very important for asynchronous prediction)
   # main_model.use_transformer = True if you want to use transformer, this will notify all modules that used advanced_prediction_method will initiate prediction with both transformer and MLP.

   main_model.autonomous = True
   # Autonomous mode makes the Model autonomous to prevent any EOF Error during Github CI workflow usage, or etc, this will prevent the Model from requesting input from you. 

   # set IntegratedPipeline Penalty rate when it output wrong answer:
   main_model.error_decay = 0.75
   main_model.use_lstm = True
   main_model.use_transformer = True
   # error_decay > 0.5 means old errors fade quickly — a class that was wrong 3 predictions ago matters less than one wrong just now, making the model less likely to output repetitive wrong answer.
   # this a flexible tunable-knob for the model recovery after error regarding wrong answers, this will propagate through prediction layers to inform about the model repetitive answer and the model calibrate its prediction immediately.


   # load your label_map from your .txt file that contains CSV format, this will be used for training and prediction.
   # window_title: the column name in your .txt file that contains the window title, 
   # label: the column name in your .txt file that contains the label.
   titles, _, label_map = main_prediction.load_labels_from_csv(
      'energy_training.txt',  # the name of your .txt file with CSV format.
      'window_title', 'label')

   # NOTE:
   # set input_dim and num_classes based on the shape of X and your y sample.
   # this are important for the MLP and Transformer model to know how many input features and output classes it has to handle.
   input_dim = X.shape[1] if X.ndim > 1 else 1
   num_classes = y.shape[1]

   main_model.model_setup(mlp_train_epochs=1000, tf_train_epochs=10, tf_lr=0.1, mlp_lr=0.5,
   lstm_train_epochs=50, lstm_lr=5e-1, lstm_hidden_dim=64, tf_heads=4, tf_d_model=32,
   error_decay=0.75)

   # use_qat argument set to False because Quantization distorts regression samples.
   # MLP Initialization is important.
   main_model.initialize_mlp_model(titles=None, rules=None, label_map=label_map, input_dim=input_dim, output_dim=num_classes, hidden_layers=[12, 17, 35], use_qat=False, qcfg=None)

   # set task to regression
   # vocab_size MUST be 1,
   # n_features is passed with len(feature_cols) of your dataset
   main_model.initialize_transformer_model(titles=None, rules=None, label_map=label_map, vocab_size=1, num_classes=num_classes, d_model=128, n_heads=4, n_features=len(feature_cols),
         attn_dropout=0.1, ffn_dropout=0.05, weight_decay=1e-4, task='regression')
   
   # LSTM input, hidden sizes and output remains flexible in regression task.
   main_model.initialize_lstm_model(input_size=1, hidden_size=32, output_size=1, dropout_rate=0.1, seed=42)

   # Memory Loading Block: This is where you load the model memory if you have previously saved it, this will allow you to continue training or prediction from where you left off.
   # This function will automatically adds the loaded weights to the current model, so you can continue training or prediction without losing any progress.
   memory_loaded, lstm_weights, transformer_weights, mlp_weights, = main_model.load_model_memory()

   # EXAMPLE WORKFLOW
   if not memory_loaded:
      # MLP Training can be skipped
      main_model.train_mlp_model(titles=None, rules=None, label_map=label_map, X=X, y=y, task='regression', train_epochs=500, momentum=0.9, lr=0.01)

      # Use dynamic_backward for regression task for better learning capabilities.
      main_model.train_transformer(titles=None, rules=None, label_map=label_map, X=X, y=y,  task='regression', d_model=128, train_epochs=10, 
         mode='dynamic_backward', lr=0.5, batch_size=4)

      main_model.train_lstm(titles=None, rules=None, label_map=label_map, raw_X=X, raw_Y=y, n_train=0.8, n_display=5, train_epochs=10, lr=0.1)
   else:
      print('[>] Memory is loaded -> skipped Training')

   results, chosen_label, confidence = main_prediction.advanced_prediction_method(
   titles=None, label_map=label_map, rules=None, # titles and rules can be set to None (Optional samples), but label_map must NOT be None.
      X=X, y=y, # you could create your own X and y samples and put it here (Optional, y sample must already be one hot encoded first).
      top_k=3, batch_size=4)
   # NOTE:
   # MLP Prediction results will not be Showed in the Terminal, MLP Training can be skipped, but MLP MUST be initialized first to avoid any Errors.

   # save Weights as a memory to the SQLite database, this will allow you to load the model memory later for further prediction.
   main_model.save_weights(memory_name, model_type='Pipeline') 
   ```

   ### [>] Continue Training with previously Loaded weights:
   ```python
   # Initialize MLP, Transformer, LSTM and samples.....

   # Load Memory from Database:
   memory_loaded, lstm_weights, transformer_weights, mlp_weights, = main_model.load_model_memory()

   # Train specific Model you want to Continue Training with previously saved Weights (Make sure Samples are the same shape that is used previously from previous Training to prevent shape errors) :
   main_model.train_mlp_model(titles=None, rules=None, label_map=label_map, X=X, y=y, task='regression', train_epochs=500, momentum=0.9, lr=0.01)

   # Use dynamic_backward for regression task for better learning capabilities.
   main_model.train_transformer(titles=None, rules=None, label_map=label_map, X=X, y=y,  task='regression', d_model=128, train_epochs=10, 
       mode='dynamic_backward', lr=0.5, batch_size=4)
  
   main_model.train_lstm(titles=None, rules=None, label_map=label_map, raw_X=X, raw_Y=y, n_train=0.8, n_display=5, train_epochs=10, lr=0.1)
   ```

  - ### [Workflow for Continual learning with Memory persistence] :
  - ```python
    # save as pipeline_setup.py (or change it with other names)
    # NOTE: this workflow is customizable specify to your needs.
    
    from AbstractIntegratedModule import IntegratedPipeline
    from AbstractIntegratedModule import PipelinePredictionManager
    from AbstractIntegratedModule import Transformer
    from AbstractIntegratedModule import QuantConfig
    from AbstractIntegratedModule import set_memory
    from AbstractIntegratedModule import save_memory
    import numpy as np
    
    # db_path is your custom initialized sqlite database name (ex: data_storage.db)
    # label_csv is the name of your .txt file that contains labels with csv format used for Prediction.
    def init_setup(db_path, X, y, memory_name=None, csv=None, new_task=None, new_config=None, cols=None, port=None):
        # set_memory() is used to load the Model's Memory, csv fie for Training, task and label map using you previouslyr given X and y samples
        # new_memory argument is used to declare a new memory name if the searched memory is not present.
        # port is used for P2P (Optional)
        if port is None:
            port = 5001

        # Boolean that will be used for Parameters for continual learning:
        # set continuous_training to True when the required task is not None or you can set your own terms for Continual learning switch.
        memory_name, label_csv, task, label_map, feature_cols, config = set_memory(db_path, X, y, new_memory=memory_name)
        continuous_training = task is not None 
    
        if label_csv is None:
            label_csv = csv
        if task is None:
            task = new_task
        if feature_cols is None:
            feature_cols = cols
        if config is None:
            config = new_config
    
        # if task and csv training file is None in the database, set your own csv training file and task that matches the actual X and y samples category (classification or regression)
    
        main_model = IntegratedPipeline(
        memory_name=memory_name,  # memory name for the Model you already initialized
        use_async=True, # local asynchronous prediction is permitted, if not PipelineAsyncManager wont start asynchronous prediction.
        agent_port=port, # this port is used to set AgentDistributedInference server (optional)
        ssl_cert_file=None, ssl_key_file=None,# provide your cert_file path or key_file path (optional)
        ssl_context=None, # used by the Agent server. (optional)
        client_ssl_context=None # used by the client. (optional)
        ) 
        
        main_prediction = PipelinePredictionManager(
            main_model, # your initialized pipeline
            label_csv=label_csv, 
            # your filename that contains the csv and contains the CSV format.
            # the Agent will automatically searched the nearby folder like: downloads, data, and desktop folder.
            target_title='window_title', label='label')
    
        if config is not None:
            # set regression config to PredictionManager for prediction on regression task:
            main_prediction.config = config
    
        # initialize label map name if its None in the memory database
        if label_map is None and not label_csv is None:
            titles, _, label_map = main_prediction.load_labels_from_csv(
                label_csv,  # the name of your .txt file with CSV format.
                'window_title', 'label')
                
    
        # Quantization config is optional
        qcfg = QuantConfig(enabled=True, w_bits=8, a_bits=8)
    
        # Set up the main model with the specified configurations you wants, this will override the default configurations of the IntegratedPipeline, 
        # you can change the parameters to suit your dataset and requirements.
        main_model.model_setup(mlp_train_epochs=1000, tf_train_epochs=10, tf_lr=0.1, mlp_lr=0.5,
                                lstm_train_epochs=50, lstm_lr=5e-1, lstm_hidden_dim=64, tf_heads=4, tf_d_model=32,
                                error_decay=0.75)
    
        return memory_name, main_model, main_prediction, task, label_csv, label_map, qcfg, feature_cols, continuous_training
    
    # handle training round for one task at a time:
    def one_train_round(continuous_training=False, memory_name, main_model, db_path, X, y, with_training=False, titles=None, rules=None, 
                    task=None, label_map=None, feature_cols=None, label_csv=None, use_qat=True, qcfg=None, config=None):
        # TRAINING BLOCK: This is where you train the MLP, Transformer, and LSTM models with the specified configurations you want.
    
        if task == 'classification':
            # NOTE:
            # set input_dim and num_classes based on the shape of X and the number of unique labels in label_map.
            # this are important for the MLP and Transformer model to know how many input features and output classes it has to handle.
            input_dim = X.shape[1] if X.ndim > 1 else 1
            num_classes = max(len(label_map), int(np.max(y)) + 1)

            # Re initialize all models everytime a new Training is started, each weights will be saved to database later.
            main_model.initialize_mlp_model(titles=titles, rules=rules, label_map=label_map, input_dim=input_dim, output_dim=num_classes, hidden_layers=[12, 17, 35], use_qat=use_qat, qcfg=qcfg)
    
            # vocab size set to 1 if titles and rules are None.
            main_model.initialize_transformer_model(titles=titles, rules=rules, label_map=label_map, vocab_size=1, num_classes=num_classes, d_model=64, n_heads=4, n_features=None,
                                                            attn_dropout=0.1, ffn_dropout=0.05, weight_decay=1e-2, task=task)
            main_model.initialize_lstm_model(input_size=1, hidden_size=32, output_size=1, dropout_rate=0.1, seed=42)
    
            # Memory Loading Block: This is where you load the model memory if you have previously saved it, this will allow you to continue training or prediction from where you left off.
            # This function will automatically adds the loaded weights to the current model, so you can continue training or prediction without losing any progress.
            memory_loaded, lstm_weights, transformer_weights, mlp_weights, = main_model.load_model_memory()
    
            if with_training and continuous_training or memory_loaded:
                main_model.train_mlp_model(titles=titles, rules=rules, label_map=label_map, X=X, y=y, task=task, train_epochs=500, momentum=0.9, lr=0.01)
                main_model.train_transformer(titles=titles, rules=rules, label_map=label_map, X=X, y=y,  task=task, d_model=64, train_epochs=10, 
                                                mode='dynamic_backward', lr=0.5, batch_size=4)
                main_model.train_lstm(titles=titles, rules=rules, label_map=label_map, raw_X=X, raw_Y=y, n_train=0.8, n_display=5, train_epochs=10, lr=0.1)
                
                # save memory right after training to your custom initialized database: (ex: to your data_storage.db)
                # This function will save the X, y, label_map, memory_name, label_csv, task, as JSON.
                save_memory(db_path, memory_name, label_csv, X, y, task, label_map)
    
                # save weights to database
                main_model.save_weights(memory_name, model_type='Pipeline') 
            else:
                print('[>] Memory is here, ignoring training')
    
        elif task == 'regression':
            input_dim = X.shape[1] if X.ndim > 1 else 1
            num_classes = y.shape[1]
    
            main_model.initialize_mlp_model(titles=titles, rules=rules, label_map=label_map, input_dim=input_dim, output_dim=num_classes, hidden_layers=[12, 17, 35], use_qat=True, qcfg=qcfg)
    
            # vocab size is always set to 1 in regression samples.
            main_model.initialize_transformer_model(titles=titles, rules=rules, label_map=label_map, vocab_size=1, num_classes=num_classes, d_model=64, n_heads=4, n_features=len(feature_cols),
                                                            attn_dropout=0.1, ffn_dropout=0.05, weight_decay=1e-2, task=task)
            main_model.initialize_lstm_model(input_size=1, hidden_size=32, output_size=1, dropout_rate=0.1, seed=42)
            memory_loaded, lstm_weights, transformer_weights, mlp_weights, = main_model.load_model_memory()
    
            if with_training and continuous_training or memory_loaded:
                main_model.train_mlp_model(titles=titles, rules=rules, label_map=label_map, X=X, y=y, task=task, train_epochs=500, momentum=0.9, lr=0.01)
                main_model.train_transformer(titles=titles, rules=rules, label_map=label_map, X=X, y=y,  task=task, d_model=64, train_epochs=10, 
                                                    mode='dynamic_backward', lr=0.5, batch_size=4)
                main_model.train_lstm(titles=titles, rules=rules, label_map=label_map, raw_X=X, raw_Y=y, n_train=0.8, n_display=5, train_epochs=10, lr=0.1)
    
                # save memory right after training to your custom initialized database: (ex: to your data_storage.db)
                save_memory(db_path, memory_name, label_csv, X, y, task, label_map, feature_cols=feature_cols, config=config)
    
                # save weights to database
                main_model.save_weights(memory_name, model_type='Pipeline') 
    
            else:
                print('[>] Regression training is skipped')
    
        else:
            print('[>] Invalid task name')
    
    # for prediction only.
    def predict(main_prediction, X, y, titles=None, rules=None, label_map=None):
        results, chosen_label, confidence = main_prediction.advanced_prediction_method(
        titles=None, label_map=label_map, rules=None, # titles and rules can be set to None (Optional samples), but label_map must NOT be None.
            X=X, y=y, # you could create your own X and y samples and put it here (Optional, y sample must already be one hot encoded first).
            top_k=3, batch_size=4)
    
        return results, chosen_label, confidence
    
    # for training only
    # if new_memory is set to None, save_memory() AbstractIntegratedModule function will automatically create a random memory name (e.g: memory-07g6g3g2vgg).
    # set new_memory to None if you are planning to do continuous learning where creating a different memory name is inefficient and took time.
    def train_run(db_path, X, y, task, pred_config=None, label_csv=None, feature_cols=None, 
                new_memory=None, with_training=True, port=None):
        memory_name, main_model, main_prediction, task, label_csv, label_map, qcfg, feature_cols, continuous_training = init_setup(db_path, X, y, memory_name=new_memory, csv=label_csv, new_task=task, new_config=pred_config, cols=feature_cols, port=port)
    
        one_train_round(continuous_training=continuous_training, memory_name, main_model, db_path, X, y, with_training,
            task=task, label_map=label_map, feature_cols=feature_cols, label_csv=label_csv, use_qat=True, qcfg=qcfg, config=pred_config)
    
        # return main_prediction for later usage (like P2P or asynchronous prediction)
        return main_prediction, main_model
        
    # one full train -> predict.
    def one_run(db_path, X, y, task=None, pred_config=None, label_csv=None, feature_cols=None, 
                new_memory=None, with_training=True, port=None):
        memory_name, main_model, main_prediction, task, label_csv, label_map, qcfg, feature_cols, continuous_training = init_setup(db_path, X, y, memory_name=new_memory, csv=label_csv, new_task=task, new_config=pred_config, cols=feature_cols, port=None)
        one_train_round(continuous_training=continuous_training, memory_name, main_model, db_path, X, y, with_training,
            task=task, label_map=label_map, feature_cols=feature_cols, label_csv=label_csv, use_qat=True, qcfg=qcfg, config=pred_config)
        
        results, chosen_label, confidence = predict(main_prediction, X, y, label_map=label_map)
    
        return results, chosen_label, confidence

    # ================== Continual learning setup for kNN Transformer (OPTIONAL, can be removed) =======================
    def knn_transformer_round(continuous_training=False, memory_name, main_prediction, db_path, X, y, with_training=False, titles=None, rules=None, 
                task=None, label_map=None, feature_cols=None, label_csv=None, use_qat=True, qcfg=None, config=None):
        if task == 'classification':
            # NOTE:
            # set input_dim and num_classes based on the shape of X and the number of unique labels in label_map.
            # this are important for the MLP and Transformer model to know how many input features and output classes it has to handle.
            input_dim = X.shape[1] if X.ndim > 1 else 1
            if label_map is not None:
                num_classes = max(len(label_map), int(np.max(y)) + 1)
            else:
                num_classes = int(np.max(y)) + 1
    
            knn_tf = main_prediction.initialize_knn_transformer(
                vocab_size=1, task='classification', num_classes=num_classes, d_model=32, n_heads=4, n_features=None, 
                memory_capacity=10000,
                memory_k=5, memory_metric='euclidean')  
    
            loaded = main_prediction.load_memory_head_setup(memory_name) # This function is used to load the saved HNSW Memory inside your (activity_log.db) database, and automatically apply the Old Memory back to the knn-augmented Transformer.
            if not loaded and with_training or continuous_training:
                losses, accs, _ = main_prediction.knn_forward_inference(X, y,
                label_map=label_map, # Label map can be safely set to None during Training phase.
                training=True, train_epochs=10, task='classification', batch_size=64,
                train_mode='dynamic_backward', lr=0.1) # for Training kNN Transformer only
    
                # save memory right after training to your custom initialized database: (ex: to your data_storage.db)
                save_memory(db_path, memory_name, label_csv, X, y, task, label_map, feature_cols=feature_cols, config=config)
                main_prediction.save_memory_head_setup(memory_name) # This function saves the Per-Head memory setup inside KNNAugmentedTransformer class to the the same database (activity_log.db) so it can be retrieved as Retrievable Memory later.
    
        elif task == 'regression':
            input_dim = X.shape[1] if X.ndim > 1 else 1
            num_classes = y.shape[1]
    
            knn_tf = main_prediction.initialize_knn_transformer(
                vocab_size=1, task='regression', num_classes=num_classes, d_model=32, n_heads=4, n_features=len(feature_cols), 
                memory_capacity=10000,
                memory_k=5, memory_metric='euclidean')  
    
            loaded = main_prediction.load_memory_head_setup(memory_name) # This function is used to load the saved HNSW Memory inside your (activity_log.db) database, and automatically apply the Old Memory back to the knn-augmented Transformer.
            if not loaded and with_training or continuous_training:
                losses, accs, _ = main_prediction.knn_forward_inference(X, y,
                label_map=label_map, # Label map can be safely set to None during Training phase.
                training=True, train_epochs=10, task='regression', batch_size=64,
                train_mode='dynamic_backward', lr=0.1) # for Training kNN Transformer only
    
                # save memory right after training to your custom initialized database: (ex: to your data_storage.db)
                save_memory(db_path, memory_name, label_csv, X, y, task, label_map, feature_cols=feature_cols, config=config)
                main_prediction.save_memory_head_setup(memory_name) # This function saves the Per-Head memory setup inside KNNAugmentedTransformer class to the the same database (activity_log.db) so it can be retrieved as Retrievable Memory later.
    
        else:
            print('[>] Invalid task name')

    def knn_train_run(db_path, X, y, task, pred_config=None, label_csv=None, feature_cols=None, 
            new_memory=None, with_training=True):
        memory_name, main_model, main_prediction, task, label_csv, label_map, qcfg, feature_cols, continuous_training = init_setup(db_path, X, y, memory_name=new_memory, csv=label_csv, new_task=task, new_config=pred_config, cols=feature_cols)
    
        knn_transformer_round(continuous_training=continuous_training, memory_name, main_prediction, db_path, X, y, with_training,
        task=task, label_map=label_map, feature_cols=feature_cols, label_csv=label_csv, use_qat=True, qcfg=qcfg, config=pred_config)

        return main_prediction, label_map

    def knn_predict_run(main_prediction, X, y, label_map=None):
        transformer_probs, attn_weights, prediction = main_prediction.knn_forward_inference(X, y,
        label_map=label_map, # Label map can be inserted in here, or you Can set this to None,
                            # if set to None this function will only returns Transformer prob and attn_weights.
        task='classification', training=False)
    
    ```
    NOTE:
    - ```one_run()``` function contains the whole Train and Predict functions, great for testing on small samples first as a validation test before you Test the Models against real samples.

    ### [USAGE EXAMPLE] :
    ```python
    from pipeline_setup import one_run
    from pipeline_setup import train_run
    import pandas as pd

    # EXAMPLE REGRESSION TASK:
    df = pd.read_csv("PJME_hourly.csv", parse_dates=["Datetime"], index_col="Datetime")
    df = df.sort_index()
    daily = df.resample("D").sum()
    
    # calender features (day of week, month, is weekend) (suit to what your dataset actually has)
    daily["dayofweek"] = daily.index.dayofweek     
    daily["month"] = daily.index.month
    daily["is_weekend"] = (daily.index.dayofweek >= 5).astype(int)
    
    # lag features (in days, not hours) (suit to what your dataset actually has)
    daily["lag_1"] = daily["PJME_MW"].shift(1)      # yesterday (lag_1 will be used in feature_cols)
    daily["lag_7"] = daily["PJME_MW"].shift(7)      # last week (same day) (lag_7 will be used in feature_cols)
    daily["lag_14"] = daily["PJME_MW"].shift(14)    # 2 weeks ago (lag_14 will be used in feature_cols)
    
    # Rolling statistics (suit to what your dataset actually has)
    daily["rolling_mean_7"] = daily["PJME_MW"].rolling(7).mean() # (rolling_mean_7 will be used in feature_cols)
    daily["rolling_std_7"] = daily["PJME_MW"].rolling(7).std()   # (rolling_std_7 will be used in feature_cols)
    # delete the first row that contains NaN values due to lag and rolling calculations
    daily = daily.dropna()

    # Feature columns: a set of list thatcontains the features you want to use for training and prediction.
    feature_cols = ["PJME_MW", "dayofweek", "month", "is_weekend",
                "lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_std_7"]
    
    X, y = '<load your X and y samples> # TASK A (e.g task A has shape (500, 8))
    # config is needed for prediction on regression tasks:
    s_X, s_y, config = get_dataset(daily, feature_cols, target_col_name="PJME_MW",
                                      window_size=30, horizon=8) # TASK B is regression type (e.g task B has shape (500, 8))
    t_X, t_y = '<load your third X and y samples> TASK C (e.g task C must have the same shape as task A and B (500, 8) for prediction later).

    # db_path is secondary SQlite database, activity_log,db remains unchanged.
    db_path = 'model_memory_storage.db' # path to your sqlite database, customizable name (must put .db in the end).

    # ========= TESTING BLOCK (for validation test) =============
    # label_csv is the name of your .txt file that contains labels with csv format used for prediction on classification task only.
    # FOR TESTING ON CLASSIFICATION TASK 
    results, chosen_label, confidence = one_run(db_path, X, y, task='classification', pred_config=None, 
                                            label_csv='ManualsTraining.txt', feature_cols=None)

    # FOR TESTING ON REGRESSION TASK
    # label_csv set to None for regression sample.
    # label map can be set to None for regression samples, labels used for prediction on regression sample will use prediction config (pred_config).
    results, chosen_label, confidence = one_run(db_path, X, y, task='regression', pred_config=config, 
                                label_csv=None, feature_cols=feature_cols)

    # ========== CONTINUOUS TRAIN AND PREDICTION OVER REAL SAMPLES =============
    # TRAIN ON TASK A
    # train_run() function will automatically load and save memory including labels and samples.
    train_run(db_path, X, y, task='classification', pred_config=None, 
              label_csv='ManualsTraining.txt', feature_cols=None)
    
    # TRAIN ON TASK B 
    train_run(db_path, s_X, s_y, task='regression', pred_config=config, 
               label_csv='energy_training.txt', feature_cols=feature_cols)
    
    # PREDICT ON TASK C (TASK C must have correlation with task A or B)
    # with_training=False will not trigger any Training.
    # eventually since you have already Trained the model on task A and B, its memory name, X and Y samples, label_map, feature_cols and config is saved to database, so prediction is now automatic, allowing users to continuously predict over the previously trained samples.
    results, chosen_label, confidence = one_run(db_path, t_X, t_y, with_training=False)
    ```   
  - Note:
    - Classification Task workflow script setup can be downloaded here: [classification_usage_script](scripts/classification_usage_scripts.py)
    - Regression task workflow example can be downloaded here: [regression_usage_script](scripts/regression_usage_scripts.py)
    - Continual learning pipeline_setup() script: [pipeline_setup](scripts/pipeline_setup.py)
    - Continual learning example script: [example_script](scripts/example_script.py)

   
5. B. Using Standalone IntegratedPipeline Transformer:
   ```python
   # if you want to use the IntegratedPipeline Transformer only, you can use this setup:
   # ideal when you want blazing Fast Transformer Training and prediction, and the Transformer weights are loaded using JSON, this made Transformer Training much more feasible and easily intuitive for Beginners who wants Complex abstraction models that can run on cheap Edge devices.

   PLACEHOLDER: change this with your actual X and y samples:
   X, y = ..., ...
   
   vocab_size = main_model.vocab_size# <your actual vocab size>.
   model_transformer = Transformer(
                  vocab_size=vocab_size
                  d_model=main_model.transformer_d_model,
                  n_heads=pipeline.transformer_heads,
                  num_classes=num_classes
                  n_features=None, # set to len(feature_cols) for regression.
                  task='classification'
              )
   # or just get your old Transformer:
   # model_transformer = main_model.model2

   sequence_inputs = main_model._features_to_sequence(X, d_model=main_model.transformer_d_model) # Converts X samples into sequences that the Transformer can recognize.
   # embedded=True will ensure that Transformer forward method will put a correct mask for the samples.
   # mode='dynamic_backward' helps Transformer to gains better accuracy for Complex vocabularies.
   model_transformer.train(sequence_inputs, y, epochs=100, mode='dynamic_backward', lr=0.1, embedded=True, batch_size=2)

   # save Transformer weights
   tf = model_transformer
   json_data = {
        'token_embedding': tf.token_embedding,
        'pos_embedding': tf.pos_embedding,
        'W_q': tf.W_q,
        'W_k': tf.W_k,
        'W_v': tf.W_v,
        'W_q_fixed': tf.W_q_fixed,
        'W_k_fixed': tf.W_k_fixed,
        'W_v_fixed': tf.W_v_fixed,
        'W_o': tf.W_o,
        'ffn1': tf.ffn1,
        'ffn2': tf.ffn2,
        'ln1_scale': tf.ln1_scale,
        'ln1_shift': tf.ln1_shift,
        'ln2_scale': tf.ln2_scale,
        'ln2_shift': tf.ln2_shift,
        'output': tf.output,
        'output_bias': tf.output_bias
    }
    serializable_data = {key: val.tolist() for key, val in json_data.items()}
    with open("transformer_weights.json", "w") as file:
        json.dump(serializable_data, file, indent=4)  # indent adds readable formatting

    #load Transformer weights
    # in here transformer_model a new IntegratedPipeline Transformer instance:
    with open('transformer_weights.json', 'r') as file:
        loaded_data = json.load(file)
    transformer_model.W_q = loaded_data['token_embedding']
    ... # and so on until output_bias.
   ```
   - Note: script setup can be downloaded here: [transformer_usage](scripts/transformer_usage.py)
   
6. C. Use kNN-Augmented Transformer:
   Note: kNN-Augmented Transformer doesn't have its own Prediction pipeline flow, meaning after the Transformer forward method is called, the probabilities of the kNN Transformer will be returned and no prediction is made, We decided to be better this way because it grants Flexibility over how Prediction will be made in your favour:
   - Example Code:
   - ```python
      # ==== Use pipeline_setup.py continual learning workflow ======
      # = for classification:
      X, y = '<your X and y samples>'
      # use any X and y for classification (plus label map using label_csv)
      main_prediction, label_map = knn_train_run(f_db_path, X, y, task='classification', pred_config=config, 
                                      label_csv="ManualsTraining.txt", feature_cols=None)
      knn_predict_run(main_prediction, X, y, label_map=label_map)

      # for regression:
      # use the previous example of regression sample (PJME_MW Sample).
      X, y, config = main_prediction.prepare_dataset(daily, feature_cols, target_col_name="PJME_MW",
                                       window_size=30, horizon=8)
      
      # label_map is None for regression sample, labels for prediction will use prediction config              
      main_prediction, _ = knn_train_run(f_db_path, X, y, task='regression', pred_config=config, 
                                      label_csv=None, feature_cols=feature_cols)
      knn_predict_run(main_prediction, X, y, label_map=None)

     
      # other ways to initialize knn Transformer:
      # Initialize kNN Transformer:
      knn_tf = sec_main_prediction.initialize_knn_transformer(
       vocab_size=1, task='<your_task>', num_classes=num_classes, d_model=32,
       n_heads=4, n_features=len(feature_cols), # pass len(feature_cols) if your task is regression, set to None if classification
       memory_capacity=10000,
       memory_k=5, memory_metric='euclidian')
     # NOTE:
     # - vocab_size and num_classes is a must to pass, meaning you have to pass the number of classes of your samples, and vocab_size of your data (can be set to vocab_size=1 for regression task)
     # - memory_capacity = the amount of memory for the kNN to hold
     # - memory_k = "K" is the central hyperparameter that defines the number of nearby training data points the algorithm looks at to make a prediction, more memory_k => more nearby training points the model can look up.

     memory_loaded = main_prediction.load_memory_head_setup(memory_name) # This function is used to load the saved PerHeadMemory used by kNN Transformer inside your (activity_log.db) database, and automatically apply the Old Memory back to the knn-augmented Transformer.

     
     # knn_forward_inference() is placed inside PipelinePredictionManager, you need to call this class to initiate the knn_forward_inference() function.
     # memory loaded -> skip Training.
     if memory_loaded:
         losses, accs, _ = main_prediction.knn_forward_inference(X, y,
         label_map=None, # Label map can be safely set to None during Training phase.
         task='regression',
         train_epochs=100, training=True, batch_size=2,
         train_mode='dynamic_backward', lr=0.1) # for Training kNN Transformer only
     else:
         print('[>] kNN Transformer memory saved, skipping Training')
     
     transformer_probs, attn_weights, prediction = main_prediction.knn_forward_inference(X, y,
     label_map=label_map, # Label map can be inserted in here, or you Can set this to None,
                            # if set to None this function will only returns Transformer prob and attn_weights.
     task='regression', training=False) # for returning kNN Transformer probabilities and attention weights only.
     # Note: - train_mode can be set to 'dynamic_backward' if you have very large dataset, this makes Transformer Q, K, V be much more dynamic and grants flexible learning behavior for large dataset.
            # - train_mode can be set to 'fixed_backward' if you have small dataset, this makes Transformer Q, K, V to stay frozen so the FFN flow will handle the Training, making Learning in very little samples possible and deterministic in behavior.
            # - y sample must be one-hot encoded manually before its passed to the function, since the function above will not automatically one-hot encode the y-sample.

      # ==== SAVING MEMORY BLOCK =====
      main_prediction.save_memory_head_setup(memory_name) # This function saves the Per-Head memory setup inside KNNAugmentedTransformer class to the the same database (activity_log.db) so it can be retrieved as Retrievable Memory later.

      # Get binary blob to save target memory:
      blob = main_model.model2.target_memory_to_bytes()
      main_model.storage.save_target_memory_row(memory_name, blob) # Save target memory row for kNN Transformer usage later


      # === LOADING MEMORY BLOCK ===
      main_prediction.pipeline.storage.load_hnsw_setup(memory_name) # This function is used to load the saved HNSW Memory inside your (activity_log.db) database, and automatically apply the Old Memory back to the knn-augmented Transformer.
      main_prediction.pipeline.storage.load_head_memory_setup(memory_name) # This function is used to load the saved HNSW Memory inside your (activity_log.db) database, and automatically apply the Old Memory back to the knn-augmented Transformer.
      main_model.storage.load_target_memory_row(memory_name) # load target memory row for kNN Transformer
 
     ```
      
     
7. To use IntegratedPipeline prediction without Transformer, Only Specialized MLP:
      Note: IntegratedPipeline without Transformer is'nt recommended due to it being weak at certain contextual prediction's, excel's at classification task's.
      - Example without transformer:
   ```python
   prediction_result = main_prediction.advanced_prediction_method( 
            [t[0] for t in test_titles],  # titles is enough for MLP Classification / or can be set to None.
            label_map,
            example_rules, # can be set to None
            X=X, y=y, # X, and Y samples can be passed here if titles and rules is None.
            top_k=3, batch_size=4
            )
   
   ```
8. Asynchronous prediction:
  - Asynchronous prediction request is important and is critical because it keeps prediction interfaces responsive, maximizes local hardware efficiency, and enables apps to handle background tasks seamlessly without waiting on remote server responses,
  - for asynchronous prediction handling, consider using this setup
```python
# Step 2
from AbstractIntegratedModule import PipelineAsyncManager
from AbstractIntegratedModule import SecurityConfig
from AbstractIntegratedModule import SecurityLevel
from pipeline_setup import train_run

# NOTE:
# All the three Models (MLP, Transformer, LSTM MUST be Initialized, Trained before initiating Asynchronous Prediction, the Initialization workflow can be seen above.)
# Replace the regular advanced_prediction_method() with this asynchronous setups:

X, y = '<replace with actual samples>'

# Use the previous pipeline_setup.py for Training only.
# Asynchronous prediction will automatically load the Trained weights
# Use the main_prediction that was loaded by train_run() for flexibility on stateful continual learning behavior.
main_prediction, main_model = train_run(db_path, X, y, task='classification', # example classification task
 pred_config=None, label_csv='ManualsTraining.txt', feature_cols=None)

print(" = TESTING ASYNCHRONOUS PREDICTION MANAGER = ")
# Set discovery secret (in production, use environment variable)
secret_key = 'my-ultra-safe-secret-key-for-authentication' # you can customize this key

# max_text_length: the maximum length of the text you want to allow for prediction, in this case we use 10000 (changeable).
# max_queue_size: the maximum number of requests you want to allow in the queue, in this case we use 100 (changeable).
# rate_limit_requests: the maximum number of requests you want to allow per minute, in this case we use 60 (changeable).
# require_api_key: whether to require an API key for prediction or not, in this case we use True for safety (changeable).
security_config = SecurityConfig(
      max_text_length=10000, # can be extended
      max_queue_size=100, # can be extended
      rate_limit_requests=60,  # 60 per minute
      require_api_key=True, #
      max_pending_tasks=50,
      request_timeout=60.0,

      # Start with no IP restrictions, you can add allowed IPs for asynchronous prediction externally, boothstrap_auth for better security
      allowed_ips=[],
      blocklisted_ips=[],
      require_bootstrap_auth = False # true for better security (Not recommended, cause less flexibility)
  )

# NOTE:
# Asynchronous Prediction Block: This is where you set up the PipelineAsyncManager for asynchronous predictions, this will allow you to make predictions without blocking the main thread and allows you to handle multiple requests concurrently.
# pass the PipelinePredictionManager of yours (main_prediction in this case), and the IntegratedPipeline of yours (here its main_model), 
# the SecurityConfig as config, and the api_key as api_key, and the max_workers of 4, more worker, means more concurrent requests (changeable), 
# the task_timeout as 30 (changeable), and the max_retries as 3 (changeable).
async_manager = PipelineAsyncManager(main_model, 
        main_prediction, # your previous initialized PipelinePredictionManager
        config=security_config, 
        state_file=None, # state file is used to load known security logs ex: ip used, ip blacklisted, etc.
        security_level=SecurityLevel.PRODUCTION, # production level security initiated
        api_key=secret_key  #set secret key you initialized
        max_workers=4, # workers to initiate asynchronous tasks, more workers, lower memory usage.
        task_timeout=30, 
        max_retries=3) # retries after failure during prediction

async_manager.start(method='Transformer_included', bootstrap_token=None) # boothstrap token is optional for better security


# NOTE:
# Asynchronous Prediction Example: This is where you make an asynchronous prediction using the PipelineAsyncManager, this will allow you to make predictions without blocking the main thread and allows you to handle multiple requests concurrently.
# payloads: this is the dictionary of payloads you want to send to the PipelineAsyncManager for prediction, in this case we use the test_titles, label_map, rules, and use_transformer as True (changeable).
# pass X and y samples for prediction, in this case we use the X and y we created earlier (Not changeable and X and y samples are must be passed here).
# api_key can be passed or set to None, if you set require_api_key to True in the SecurityConfig, then you must pass the api_key here.
# chunk_size: this is the chunk size you want to use for the prediction, in this case we use 1000 because our sample is large, and we require larger chunks to save memory and prevent memory overhead (changeable).
# client_ip (optional): this is the client IP you want to use for the prediction, in this case we set it to None (changeable, client_ip is a string, not listsor dicts).
# max_predictions: this is the maximum number of predictions you want to allow for the model to predict on each samples you have provided, in this case we use 3 max predictions, after that the model will abort all predictions (changeable).
# stop_on_error: this is the boolean flag you want to use for the prediction, in this case we set it to False, meaning if its False, when the model encounters an error during prediction, it will continue to predict the next sample, set to True if you want the model to stop on the first error (changeable).
# overall_timeout: this is the overall timeout you want to use for the prediction, in this case we set it to 20000 seconds, meaning if the model takes longer than 20000 seconds to predict, it will abort the prediction (changeable).

# IMPORTANT NOTE: the async_predict variable will return all the prediction results, prediction success, failures, so you can directly see how the model predicts each batch of the given sample.
# test_titles and rules are can be set to None if not needed.
payloads = {'test_titles': test_titles, 'label_map': label_map, 'rules': rules, 'use_transformer': True}
async_predict = async_manager.prediction_method(payloads, X, y_samples=y, chunk_size=1000,
                 max_predictions=3, task="auto", timeout=1000,
                 api_key=api_key, client_ip=None, overall_timeout=20000,
                 stop_on_error=False)

print(f'[=] Results: {async_predict}')


# NOTE: This function below MUST require test_titles or titles, label_map and example rules:
# pair with your api_key and samples
# (NOTE: This function is better used if you have test_titles, label_map and rules)
print('[==] Initiating advanced batch prediction')
predicted_output = async_manager.advanced_batch_prediction(test_titles, label_map, rules, 
         X=None, y=None, # provide your initialized X and y samples (Also Optional, can be set to None)
         api_key=secret_key, client_ip=None) # you can add client_ip to provide a robust authentication paired with secret_key
# for better and faster advanced prediction when using titles and rules, consider using advanced batch prediction like in the above example

```
[=] Note:
 - Asynchronous prediction used Event loop that handles incoming request, There are conditions where event loop will not start and can't accet requests:
   - CPU Above > 95%    - Disk space is < 100 MB
   - RAM above > 95%
 - When event loop is not triggered, Asynchronous prediction can't be initiated and must be restarted/retried.
 - Script setup can be downloaded here: [async_script](scripts/async_script.py)

9. Peer-to-Peer Probability coordination:
   - Each peer is both server and client simultaneously for robustness and resilience during during P2P.
   - To Make the Agent cooperate with other peers, consider using this setup:
   - [=] for ensemble prediction from multiple peers, exchanging predicted label with each other, consider using this setup:
```python
# NOTE:
# All three Models (MLP, Transformer and LSTM) must be Initialized and Trained first before initiating P2P.
# Consider using the previous pipeline_setup.py before Prediction for stateful continual learning behavior
from AbstractIntegratedModule import CohesiveAgentDeployment
from AbstractIntegratedModule import PipelinePredictionManager
from pipeline_setup import train_run
import asyncio
import traceback

# =========== P2P ====================
print("=== SECURE PEER-TO-PEER CLUSTER ===")

# CohesiveAgentDeployment is deeply tied and coupled with AgentDistributedInference,
# if you already set an SSL cert and key, CohesiveAgentDeployment will use the SSL directly from AgentDistributedInference
# allowing secure socket to be used directly by CohesiveAgentDeployment


# example task (change to regression if yours are regression task)
# function must be async to use the await syntax (Non-blocking)
async def p2p_tasks(X=None, y=None, titles=None, rules=None, task='classification', prediction_manager=None, main_model=None,, secondary_model=None):
   main_model.distribution.enable_ssl = False # set to false if you dont have SSL key and CERT, this code would instruct AgentDistributedInference that you don't have SSL, and provide you a regular unsecured socket (Not necessary for production)
   secondary_model.distribution.enable_ssl = False

   # NOTE:
      # shared_auth_token : the secret_key you have alread made
      # trusted networks is a list (must be list), that contain allowed IPs for networking.
      # pass IntegratedPipeline (here its main_model), and PipelinePredictionManager (here its main_prediction).
      # agent memory_name can be anything you want.
      # pass target_titles and label_name (matches the target_title you used during loading your label_map inside your .txt file.)

      # enable_peers : allow an agent to communicate with other agent.
      # security_level:
         # PRODUCTION: secure for P2P networking,
         # DEVELOPMENT: not-secure for P2P networking (use this for testing)
   # Agent 1 - Primary (Port 5555)
   agent1 = CohesiveAgentDeployment(
      pipeline=main_model, # main_model is your initialized integrated pipeline
      memory_name="agent_primary", # any name you want for the agent.
      filename=<filename>, # name of your .txt file that contains the CSV format and training labels
      target_title=<title_name>, 
      label_name=<label_name>,
      security_level="PRODUCTION", # production level security
      enable_peers=True, # allow peer discovery
      trusted_networks=['127.0.0.1/32', '192.168.1.0/24'], # for trusted networks, you need to provide the list of IPs of your peers.
      peer_discovery_port=5555, # peer port to start P2P
      shared_auth_token=secret_key, # your previous initialized secret_key
      predict_manager=prediction_manager, # your prediction manager
      peer_config = <'your_peer_ip_lists.json'> # you need to create .json file that contains your peer IP and Port lists
      consecutive_peer_config = <'your_second_fallback_peer_ip_lists.json'> # same for this one too, but for fallback.
      )
   
   # Agent 2 - Secondary (Port 5556)
   agent2 = CohesiveAgentDeployment(
      pipeline=secondary_model,
      memory_name="agent_secondary",
      filename=<filename>,
      target_title=<title_name>,
      label_name=<label_name>,
      security_level="PRODUCTION",
      enable_peers=True, # agent is allowed to find peers
      trusted_networks=['127.0.0.1/32', '192.168.1.0/24'],
      peer_discovery_port=5556,
      shared_auth_token=secret_key,
      predict_manager=prediction_manager,
      peer_config = <'your_peer_ip_lists.json'> # you need to create .json file that contains your peer IP and Port lists
      consecutive_peer_config = <'your_second_fallback_peer_ip_lists.json'> # same for this one too, but for fallback.
      )

   # Note: CohesiveAgentDeployment contains ConsecutivePeerAgent that can start a server once ensemble prediction from peer is started
   # be advised to stop the server too before shutdown-ing CohesiveAgentDeployment cluster

    # pair config needed for for security using key for better security during message-to-message share, (PEER_KEY_AB must be hidden from public).
    PEER_KEY_AB = "<your-peer-for-node-a-and-b>"
    key_ab = PEER_KEY_AB.encode("utf-8")

    # "node-a" and "node-b" can be changed to whatever string user liked.
    # agent1 is "node-a", while agent2 used "node-b".
    agent1.peer_configure("node-a", {"node-b": key_ab},
        peer_addresses={("10.0.0.2", 5655): "node-b"}, # IP must be different (depend on the machine), port must match with agent2. user can put this peer_address in known_peers inside consecutive_peer_config.json.
        rule_peers={"node-b"}) # rule_peers argument helps to send test_titles/rules to agent2 (node-b).
      
    agent2.peer_configure("node-b", {"node-a": key_ab},
        peer_addresses={("10.0.0.1", 5655): "node-a"}, # port must match with agent1, user can put this peer_address in known_peers inside consecutive_peer_config.json.
        rule_peers={"node-a"})  # rule_peers argument helps to send test_titles/rules to agent1 (node-a).
   
   try:
      # Start both agents
      print("\n🚀 Starting Agent 1...")
      await agent1.start()
      print("✅ Agent 1 started on port 5555")
      
      print("\n🚀 Starting Agent 2...")
      await agent2.start()
      print("✅ Agent 2 started on port 5556")
      
      # Give servers time to fully bind
      await asyncio.sleep(2)
      
      # Get API keys
      api_key = agent1.get_api_key()
      print(f"\n🔑 Using API Key: {api_key[:20]}...")

      texts = {"test_titles": test_titles, "label_map": label_map, "rules": rules, # test_titles and rules are Optional samples, can be set to None.
   'X': None, "y":None, "use_transformer": True, "agent_id": agent_id} # (X and y are optional samples here too)
      # Important Note: If you set titles and rules to None, you must provide X and y samples for prediction, otherwise the models cant predict anything.

      # texts dictionary must contain test_titles, label_map, and rules that you can assign,
      # agent ID can be strings, int, or floats, recommendded to make it long for better security.
      agent1.pipeline.use_transformer = False # set agent1 pipeline to not use transformer for efficient processing in ARM64 env.
      agent2.pipeline.use_transformer = False
         
         # Make prediction with peer ensemble
         # Connection will be guaranteed successfull during discovery.
      result = await agent1.multi_modal_peer_ensemble_prediction(
            texts=texts,
            api_key=api_key,
            method='advanced',
            disable_sync=True
         )  # await using asyncio, multi_modal_peer_ensemble is already async by design (Inside ConsecutivePeerAgent), no need to put asyncio.run()

      # must have agent2 peer ensemble function after agent1 peer ensemble prediction function, 
      # so agent1 can receive agent2 peer ensemble prediction request.
      result2 = await agent2.multi_modal_peer_ensemble_prediction(
            texts=texts,
            api_key=api_key,
            method='advanced',
            disable_sync=True
         )

      print(f"\n📊 Ensemble Result for Agent 1:")
      print(f"   Prediction: {result.get('prediction', 'N/A')}")
      print(f"   Confidence: {result.get('confidence', 0):.2%}")

      print(f"\n📊 Ensemble Result for Agent 2:")
      print(f"   Prediction: {result2.get('prediction', 'N/A')}")
      print(f"   Confidence: {result2.get('confidence', 0):.2%}")

      # Keep running briefly
      print("\n⏳ Cluster stable. Waiting 5 seconds before shutdown...") # 5 seconds before shutdown.

      # stop ConsecutivePeerAgent servers inside CohesiveAgentDeployment.
      agent1._peer_agent.stop_server() # ._peer_agent is ConsecutivePeerAgent
      agent2._peer_agent.stop_server()

      await asyncio.sleep(5)

   except Exception as e:
      print(f"\n❌ Error in cluster: {e}")
      traceback.print_exc()
      
   finally:
      print("\n🛑 Shutting down cluster...")
      await agent1.shutdown()
      await agent2.shutdown()
      print("✅ Cluster shutdown complete")

# Initiate tasks:
if __name__ == '__main__':
   X, y = '<your classification sample>'

   # match to your own task (classification or regression based on your samples)
   # if you have X samples, you can use the previous prediction_manager loaded by train_run() for stateful continual learning behavior
   prediction_manager, main_model = train_run(db_path, X, y, task='classification', pred_config=None, 
              label_csv='ManualsTraining.txt', feature_cols=None, port=5000) # use port 5000
   # Loads a new secondary IntegratedPipeline instance (secondary prediction manager isnt needed) and train it
   # this new instance used a different port for P2P so it doesnt conflict with other instance
   _, secondary_model = train_run(db_path, X, y, task='classification', pred_config=None, 
              label_csv='ManualsTraining.txt', feature_cols=None, port=5001) # use port 5001

   # insert the IntegratedPipeline instance and PipelinePredictionManager for Prediction during P2P
   # insert secondary IntegratedPipeline model for p2p to make sure no same instance share the same port.
   p2p_tasks(X, y, titles=None, rules=None, task='classification', prediction_manager=prediction_manager, model=main_model, secondary_model=secondary_model)

   # We use the previous PJME_MW for example only (change with your actual sample)
   daily = ...
   feature_cols = ...
   X2, y2, config = secondary_manager.prepare_dataset(daily, feature_cols, target_col_name="PJME_MW",
                                    window_size=30, horizon=5)

   prediction_manager, main_model = train_run(db_path, X2, y2, task='regression', pred_config=config, # get your previous pred_config. 
              label_csv=None, feature_cols=len(feature_cols), port=5003) # use port 5003
   # Loads a new secondary IntegratedPipeline instance (secondary prediction manager isnt needed) and train it
   # this new instance used a different port for P2P so it doesnt conflict with other instance
   _, secondary_model = train_run(db_path, X2, y2, task='regression', pred_config=config, 
              label_csv=None, feature_cols=len(feature_cols), port=5004) # use port 5004

   p2p_tasks(X2, y2, titles=None, rules=None, task='regression', prediction_manager=prediction_manager, model=main_model, secondary_model=secondary_model)

```
[NOTE] Important Note: 
    - This setup outputs the given predicted label of an input directly, making P2P more flexible and fast.
    - This setup used Hybrid feature in prediction handling, Asynchronous prediction request, and Synchronous prediction handling. Synchronous prediction does block code execution for a few seconds, it was used for a few reason here, such as:
       - allowing a more slower traffic between agents, preventing other agent to get the same peer prediction over time, making each interaction equals and each peer can receive different peer prediction output.
       
[>] You can download this setup here for a direct test: [P2PDirectTest.py](P2P_Setups/P2PDirectTest.py)

   - [>] for probability coordination, locally, get peers data from database or via socket.
```python
# step 4
# X_generated is an X samples generated from using dataset converted into Vectors.
dataset, X_generated = main_model.data_preparation(test_titles, label_map)
# sequence inputs for Transformer
sequence_inputs = main_model.sequence_encoding(dataset)
# NOTE:
# if you have X samples:
# sequence_inputs = main_model._features_to_sequence(X)
# ignore the dataset version.


# type='Hybrid' = Transformer probabilities will be present for ensemble weighting with MLp probabilities
# type='others' = Transformer probabilities will be ignored, and ensemble weighting will not be initiated as MLP probs will be used.
peer_probability_calibration = main_model.predict_proba(sequence_inputs, X, type='Hybrid', embedded=True) # peer-to-peer calibration is inside this function
```
[NOTE] Note: the peer calibration coordination has a chance of triggering if both MLP and Transformer prediction doesn't agree on certain output. Consider using this setup below for using stand-alone peer-to-peer main function without being wrapped in other parent function, allowing flexible and auditable peer-to-peer sharing for probability coordination:
```python
from AbstractIntegratedModule import WeightedEnsemblePredictor
from AbstractIntegratedModule import Transformer

# Initialize the ensemble helper class:
# main_model.distribution is the AgentDistributedInference for Handling samples:
ensemble_method = WeightedEnsemblePredictor(main_model, main_model.distribution, memory_name) # consider using the same memory name used in your previous pipeline


# Suit based on what samples you have, n_features can be set to None for classification, or used in regression samples.
# use your own vocab_size, in this case we use the old initialized vocab_size:
transformer = Transformer(
   vocab_size=main_model.vocab_size, d_model=32, n_heads=4, num_classes=num_classes, learning_rate=0.1, n_features=None, task='classification') # you can audit how much parameter the transformer needs.
main_model.model2 = transformer # overwrite previous transformer initialization in IntegratedPipeline

# main_model.distribution is AgentDistributedInference() class
# consider using ssl for secure peer to peer coordination
# main_model.distribution.ssl_cert_file = <path_to_your_ssl_cert_file> 
# main_model.distribution.ssl_key_file = <path_to_your_ssl_key_file>

# Create Sequence input that Transformer can Process:
sequence_input = main_model._features_to_sequence(X)
transformer_probs, attn_weights = transformer.forward(sequence_input)

# use your X and y samples here samples here
# set embedded to always True for Transformer forward method.
probs = ensemble_method.predict_ensemble(sequence_input, X, y, method='dynamic', embedded=True)
# 3 options for ensemble weighting method:
# 1. dynamic: allow flexible, efficient weighting from both transformer and MLP,
# 2. meta: for a much more in-depth weighting from both model,
# 3. calibration: allow calibrating probability for both model outputs based on both best weights assembling.

# Get Models Agreement from previous ensemble prediction:
agreement = main_model.agreement

# start server to initiate socket for P2P listener
main_model.distribution.start_server()

# set connection timeout (Optional)
main_model.distribution.connection_timeout = 150 # 150 seconds before timeout
calibrated_probability = main_model._handle_distributed_connections(probs, attn_weights, sequence_input, agreement)

# if an Agent experience a failure on tasks, consider using this function to reduce peer trust for safer flexible coordination:

# main_model.distribution.report_failure(id(main_model), '<task_name>', reason='<unknown>') # you can add the task_name and reason
# main_model.distribution.print_network_status() # to show other peers info.
```
[NOTE] Note: this calibrated_probability is later used to calculate confidence and chosen output based on given label_map.
   - Consider checking:
     - [multi_agent_client.py](P2P_Setups/multi_agent_client.py) for a In-depth start for client testing.
     - [multi_agent_server.py](P2P_Setups/multi_agent_server.py) for a In-depth start for server testing.
   - If you get undefined NoneType Behavior when using .accept(), consider see [Troubleshooting](#Troubleshooting) Issue 7 for a Quick fix.

10. SNN Prediction Usage (Separated from IntegratedPipeline):
    - Example usage:
    - This SNN setup can be made continual learning. 
    - ### [CLASSIFICATION TASK AND REGRESSION TASK] :
    - ```python
      from AbstractIntegratedModule import train_snn_network
      from AbstractIntegratedModule import snn_predict
      from AbstractIntegratedModule import initialize_snn_network
      from AbstractIntegratedModule import set_memory
      from AbstractIntegratedModule import save_memory
    

      # if your X samples (for regression and classification) has large values, consider re-scaling your X samples to lower range to [-1, 1] to prevent Exploding gradients.
      
      # X = main_model._safe_to_2d_float(X) if your X samples has len(X.shape) > 2 or you can reshape the X yourself using X.reshape(...).

      # load existing memory if present.
      # X, y, memory name is just a placeholder (replace it).
      X, y, memory_name = ..., ..., None.
      db_path = 'snn_memory.db' # -> just a placeholder, change it.
      
      _, label_csv, task, label_map, _, _ = set_memory(db_path, X, y, new_memory=memory_name)
      
      # n_hidden and seed can be changed and flexible.
      # X, y, and label map is a must samples to pass.
      net, hidden_layer, utility = initialize_snn_network(X, y, label_map, n_hidden=64, seed=42)
      # for regression tasks:
      reg_net, reg_hidden_layer, reg_utility = initialize_snn_network(X, y, label_map=None, task=task, n_hidden=65, seed=0)
      # label mapcan be set to None so the SNN 
    
      encoder, net, reports, warnings = train_snn_network(X=X, y=y, epochs=50,
            net=net, hidden_layer=hidden_layer, task='<your_task>', # pass your net, hidden_layer and task (can be classification and regression)
            batch_size=32, n_steps=20, # n number of steps for Input encoding for Noise robustness, higher steps, higher robustness from Noise.
            n_hidden=64, lr=2e-3,  # pass hidden layers (n_hidden) for the SNN Network (n_hidden must match the previous initialized n_hidden), and learning rate for the SNN network.
            pretrain_steps=200, unsupervised_stdp=False # pretrain steps can be set to 0 if unsupervised_std is set to False (This is for STDP Unsupervised leearning for the SNN before BPTT Training in order to shape better Weights)
            )
          # This function already includes diagnostic modules for the Whole SNN network to give you a Clearer picture of the SNN Overall Conditions (ex: Dead neurons total) before real Prediction is made.
          # Very High Dead neurons is a sign of Bad development, consider to Increase hidden layers or learning rate in order for the Model to improve.


      # Save memory after Training:
      save_memory(db_path, memory_name, label_csv, X, y, task, label_map)

      # x must be a two dimensional sample, if X.ndim > 2, consider reshaping the X to be a 2D sample safely.
      results = snn_predict(X=X, y=y, task=task, label_map=label_map, encoder=encoder, net=net)
      # net is the SNNNetwork Class, and Encoder is PoissonEncoder, both are required for Prediction and must be passed in this function, consider saving the SNN net and the encoder using json for later use.
      # Small Note:
      # - This architecture is not guaranteed to work best for Classifying tabular datas, its good for time series event based activity classification.
      ```
      
11. Cross-Session availability:
   - To use Cross-session avialability to transfer or import memory, consider using this setup:
     - ```python
       main_model._cross_session_availability() # cross session capability function
       ```

12. As an option, You can add more feature's directly to what it should predict, behave using rules you have given, Create a visual dashboard, create a distributed mesh of this agent, and much more features you can try.

________________________________________________________________________________________
## Troubleshooting
1. Issue 1: "ModuleNotFoundError: No module named 'AbstractIntegratedModule'" When using the binary version of the library,
Solution:

   - [>] Verify the binary file is in the correct location:
   ```
   ls -la AbstractIntegratedModule*.so  # Linux
   dir AbstractIntegratedModule.pyd     # Windows
   ```
   

   - [>] Check Python path:
   ```
   python -c "import sys; print('\n'.join(sys.path))"
   ```
   - [NOTE] Note: - Move binary to project root if not already there
      - Ensure you're using Python 3.13 of the supported version.
      
2. Issue 2: "ImportError: DLL load failed" when using binary version of the library (For Windows)
Solution:

   - 1. Ensure AbstractIntegratedModule.pyd is in your project root
   - 2. Install Visual C++ redistributables:
      Download from: https://support.microsoft.com/en-us/help/2977003
   - 3. Verify Python architecture (32-bit vs 64-bit) matches the .pyd file


3. Issue 3: "Permission denied" when using binary version of the library (for Linux/Raspberry Pi)
[>] Solution:
   - ```
     # Make sure you have read permissions
     chmod 644 AbstractIntegratedModule.cpython-39-*.so
     # If in virtual environment, ensure it's activated
     source venv/bin/activate
    ```

4. Issue 4: Missing Dependencies when using binary
[>] Solution:
    - ```
      # Reinstall all dependencies
      pip install --upgrade pip setuptools wheel
      pip install numpy pandas scikit-learn matplotlib scipy requests
     
      # Verify installation
      pip list
      ```

5. Issue 5: Virtual Environment Issues
[>] Solution:
    - ```
      # Deactivate current environment
      deactivate

      # Create a fresh virtual environment
      python -m venv fresh_venv

      # Activate it
      source fresh_venv/bin/activate  # Linux/Raspberry Pi
      # or
      fresh_venv\Scripts\activate     # Windows

      # Reinstall
      pip install --upgrade pip
      pip install numpy pandas scikit-learn matplotlib scipy
      ```

6. Issue 6: Raspberry Pi - "Bus error" or Performance Issues
Solution:
   - [>] Ensure adequate swap space:
      ```
      free -h  # Check current swap
      sudo nano /etc/dphys-swapfile  # Increase if needed
       ```
   - Close unnecessary applications before running
   - Consider using a faster SD card (UHS-I or better)
     
7. Issue 7: P2P Undefined Connection:
   If you get this warning:
   - ```
     [❌] Failed to connect to <host>:<port>: Nonetype object has no attribute .accept()
     ```
     - [=] Solution:
     - ```
       # initiate socket first
       main_model.distribution.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
       main_model.distribution.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
       main_model.distribution.socket.bind(('0.0.0.0', self.port)) # self.port could be changed with other ports
       main_model.distribution.socket.listen(5) # listens for 5 seconds
       ```
8. Issue 8: Cannot compare using '<' with str and float data:
   - This happens when one of the labels extracted from your CSV file has NaN value, consider replace NaN with actual labels.

9. Issue 9: Failed authentication during asynchronous prediction:
   - Solution: Ensure API_KEY is initialized inside PipelineAsyncManager like this:
   - ```python
      async_manager = PipelineAsyncManager(main_model,
      main_prediction, # your previous initialized PipelinePredictionManager
      config=security_config,
      state_file=None, # state file is used to load known security logs ex: ip used, ip blacklisted, etc.
      security_level=SecurityLevel.PRODUCTION, # production level security initiated
      api_key=secret_key # set secret key you initialized <- THIS IS IMPORTANT
      max_workers=4, # workers to initiate prediction, more workers, more capabilities to process prediction requests.
      task_timeout=30,
      max_retries=3 ) # retries after failure during prediction
     ```
     - And make sure you also initialized api_key in the predict function that requires api_key:
        ```
        async_manager.predict(...., ...., api_key=api_key, ...)
        ```

## License
[>] LICENSE: - MIT (2026) || See [LICENSE](LICENSE) for more information.








