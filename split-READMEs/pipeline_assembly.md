### PipelineAssembly Intro:
- PipelineAssembly is a helper module specifically designed for providing a way to build regular scikit-learn Pipelines that contain scikit-learn models (MLP, Transformer. RandomForest) that each Model parameters and weights inside the regular Pipeline is already registered to be saved into an external memory (SQLite database). In short, this module is a gateway to connect to the SQLite database to form stateful continual learning behavior.

- Benefits:
  - Saving model parameters and arguments are cheap without quickly accumulate as storage bloat as it was converted to binary (BLOB) inside the SQLite database and JSON for simpler parameter arguments.
  - Model parameters retrieval only requires user to only pass the X, y samples and the model used, as arguments to the save_to_database() function, no constant memory strings to remember to load saved parameters and weights. This provides user flexibility allowing them to continuously train their single model on other samples without creating its own specific memory name strings for each saved Model parameters.

- Flow:
<img width="1536" height="1024" alt="Alur PipelineAssembly Empat Langkah" src="https://github.com/user-attachments/assets/0d9e1f7e-6736-40f6-ace0-69b6d876863c" />
________________________________________________________________________________________________

### Requirements:
- Python v3.11 - 3.14
- Scikit-learn version > 1.4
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
   - TransformedTargetRegressor with regressor SGDRegressor model,

   - Scikit-learn models that aren't listed above are not supported to run PipelineAssembly (Future updates will guarantee).


### Quick usage:
- Example Using single MLP model:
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

# initialize PipelineAssembly:
mod = PipelineAssembly(mlp_defaults=defaults)
model_name = "mlp" # "mlp" name is freely customizable, can be change to any name (Must be str object).

# register to PipelineAssembly:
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
# define your MLP and its hyperparams inside MODEL Dict, Note that the params, hyperparams and arguments used in the MLP class have the same similarity like the previous (defaults) dictionary.
# MODEL can store many MLP class more than 1 inside the dictionary, allowing users to save as many models as possible.
# for example here we only use 1 MLP Model.
# ex: 5 separate MLP class, requires 5 separate model_name string you need to create.

# choose the model based on model_name string.
chosen_model = MODEL[model_name]()  # <- pass with extra ().


# ________________________ Model parameters and weights retrieval ________________________
# Imputer + scaler are fitted on training data only (no leakage).
# Scaling matters a lot for MLPs
# like= parameter is used to compare the loaded model with the new model you choose
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    # This function assembles a new Pipeline with the saved model parameters and weights.
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    # preprocess with the loaded imputer and scaler (IMPORTANT FUNCTION) after build_pipeline().
    mod.update(pipe, X_train, y_train)

else:
    # Build entirely new Pipeline() class with the Model you want
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________
# only save if saved_model is fully None.
if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    # skip saving the model parameters if previous model parameters are loaded.
    print('[>] Saved model loaded, saving model is not needed')

```

### Usage documentations:
- This documentations below are explaining how to use PipelineAssembly using regular scikit-learn Pipeline and TransformedTargetRegressor that contains classification or regression model:
- [Classification Models:](#classification-models)
   - [PipelineAssembly using RandomForest](#using-randomforestclassifier)
   - [PipelineAssembly using LogisticRegression](#using-logisticregression)
   - [PipelineAssembly using SGDClassifier](#using-sgdclassifier)
- [Regression Models](#regression-models)
  - [PipelineAssembly using LinearRegression](#using-linearregression)
  - [PipelineAssembly using Ridge](#using-ridge)
  - [PipelineAssembly using SGDRegressor](#using-sgdregressor)
  - [PipelineAssembly using TransformedTargetRegressor with SGDRegressor](#using-transformedtargetregressor-with-sgdregressor)
  - [PipelineAssembly using TransformedTargetRegressor with Ridge](#using-transformedtargetregressor-with-ridge)
  

## Classification models:

### Using RandomForestClassifier
```python
# ____________ setup _____________
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from AbstractIntegratedModule import PipelineAssembly

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
mod = PipelineAssembly()
model_name = "rand_forest_classifier" 
mod.register(RandomForestClassifier, model_name) 

db_path = "memory_storage.db" 
conn = mod.init_db(db_path) 
mod.list_memories(conn) 

# ___________________ model setup ____________________________________
MODEL = {model_name: lambda: RandomForestClassifier(n_estimators=300, oob_score=True,random_state=42, n_jobs=-1)}
chosen_model = MODEL[model_name]() 


# ________________________ Model parameters and weights retrieval ________________________
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    mod.update(pipe, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')

```

   
### Using LogisticRegression
```python
# ____________ setup _____________
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from AbstractIntegratedModule import PipelineAssembly

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
mod = PipelineAssembly()
model_name = "logistic_regression" 
mod.register(LogisticRegression, model_name) 

db_path = "memory_storage.db" 
conn = mod.init_db(db_path) 
mod.list_memories(conn) 

# ___________________ model setup ____________________________________
MODEL = {model_name: lambda: LogisticRegression(max_iter=20000, tol=1e-3, random_state=42)}
chosen_model = MODEL[model_name]() 


# ________________________ Model parameters and weights retrieval ________________________
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    mod.update(pipe, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')

```

### Using SGDClassifier
```python
# ____________ setup _____________
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from AbstractIntegratedModule import PipelineAssembly

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
mod = PipelineAssembly()
model_name = "sgd_classifier" 
mod.register(SGDClassifier, model_name) 

db_path = "memory_storage.db" 
conn = mod.init_db(db_path) 
mod.list_memories(conn) 

# ___________________ model setup ____________________________________
MODEL = {model_name: lambda: SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-3, random_state=42)}
chosen_model = MODEL[model_name]() 


# ________________________ Model parameters and weights retrieval ________________________
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    mod.update(pipe, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')

```

## Regression Models:

### Using LinearRegression
```python
# ____________ setup _____________
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from AbstractIntegratedModule import PipelineAssembly

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
mod = PipelineAssembly()
model_name = "linear_regression" 
mod.register(LinearRegression, model_name) 

db_path = "memory_storage.db" 
conn = mod.init_db(db_path) 
mod.list_memories(conn) 

# ___________________ model setup ____________________________________
MODEL = {model_name: lambda: LinearRegression()}
chosen_model = MODEL[model_name]() 


# ________________________ Model parameters and weights retrieval ________________________
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    mod.update(pipe, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')

```

### Using Ridge
```python
# ____________ setup _____________
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from AbstractIntegratedModule import PipelineAssembly

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
mod = PipelineAssembly()
model_name = "ridge" 
mod.register(Ridge, model_name) 

db_path = "memory_storage.db" 
conn = mod.init_db(db_path) 
mod.list_memories(conn) 

# ___________________ model setup ____________________________________
MODEL = {model_name: lambda: Ridge(100.0)}
chosen_model = MODEL[model_name]() 


# ________________________ Model parameters and weights retrieval ________________________
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    mod.update(pipe, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')

```

### Using SGDRegressor
```python
# ____________ setup _____________
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import train_test_split
from AbstractIntegratedModule import PipelineAssembly

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
mod = PipelineAssembly()
model_name = "sgd_regressor" 
mod.register(SGDRegressor, model_name) 

db_path = "memory_storage.db" 
conn = mod.init_db(db_path) 
mod.list_memories(conn) 

# ___________________ model setup ____________________________________
MODEL = {model_name: lambda: SGDRegressor(
        loss="huber",
        epsilon=1.35,
        penalty="elasticnet",
        alpha=1e-3,
        l1_ratio=0.2,
        random_state=42,
    )}
chosen_model = MODEL[model_name]() 


# ________________________ Model parameters and weights retrieval ________________________
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    mod.update(pipe, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')

```

### Using TransformedTargetRegressor with SGDRegressor
```python
# ____________ setup _____________
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDRegressor
from AbstractIntegratedModule import PipelineAssembly

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
mod = PipelineAssembly()
model_name = "trans_target_reg" 
mod.register(TransformedTargetRegressor, model_name) 

db_path = "memory_storage.db" 
conn = mod.init_db(db_path) 
mod.list_memories(conn) 

# ___________________ model setup ____________________________________
MODEL = {model_name: lambda: TransformedTargetRegressor(
        regressor=SGDRegressor(
            loss="huber",
            epsilon=1.35,
            penalty="elasticnet",
            alpha=1e-3,
            l1_ratio=0.2,
            random_state=42,
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )}
chosen_model = MODEL[model_name]() 


# ________________________ Model parameters and weights retrieval ________________________
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    mod.update(pipe, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')

```

### Using TransformedTargetRegressor with Ridge
```python
# ____________ setup _____________
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from AbstractIntegratedModule import PipelineAssembly

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
mod = PipelineAssembly()
model_name = "trans_target_reg_2" 
mod.register(TransformedTargetRegressor, model_name) 

db_path = "memory_storage.db" 
conn = mod.init_db(db_path) 
mod.list_memories(conn) 

# ___________________ model setup ____________________________________
MODEL = {model_name: lambda: TransformedTargetRegressor(
        regressor=Ridge(100.0),
        func=np.log1p,
        inverse_func=np.expm1,
        
    )}
chosen_model = MODEL[model_name]() 


# ________________________ Model parameters and weights retrieval ________________________
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    pipe = mod.build_pipeline(saved, imputer, scaler)   
    mod.update(pipe, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')

```
