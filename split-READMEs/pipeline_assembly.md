### Usage documentations:
- This documentations below are explaining how to use PipelineAssembly using regular scikit-learn Pipeline and TransformedTargetRegressor that contains classification or regression model:
- [Functions explanation](#functions-explanations)
- [Classification Models:](#classification-models)
   - [PipelineAssembly using RandomForestClassifier](#using-randomforestclassifier)
   - [PipelineAssembly using LogisticRegression](#using-logisticregression)
   - [PipelineAssembly using SGDClassifier](#using-sgdclassifier)
- [Regression Models](#regression-models)
  - [PipelineAssembly using LinearRegression](#using-linearregression)
  - [PipelineAssembly using Ridge](#using-ridge)
  - [PipelineAssembly using SGDRegressor](#using-sgdregressor)
  - [PipelineAssembly using TransformedTargetRegressor with SGDRegressor](#using-transformedtargetregressor-with-sgdregressor)
  - [PipelineAssembly using TransformedTargetRegressor with Ridge](#using-transformedtargetregressor-with-ridge)
  - NOTE: some parameters are unsaved by PipelineAssembly, for more details, read:
    - path: [unsaved_params.md](unsaved_params_docs.md)
  


______________________________________________________________________________________________________________

### Functions explanations
- Functions that are important for initiating external memory setup:

- **PipelineAssembly(hyper_setup=None, mlp_defaults=None, linear_hyper=None, sgd_avg_state=None,
                 sgd_hyper=None, sample_rows=5000, blob_key=None, trust_blobs=False)**

   - > Default usage (for only MLP model) = PipelineAssembly(mlp_defaults=defaults)
   - > Default usage (for other models except MLP) = PipelineAssembly() # no arguments.
   - Constructor parameters (all optional)
    -------------------------------------
    - **hyper_setup** : list of str, or None (default)
        MLPClassifier only. Which MLP settings are saved. None saves every setting. A list saves only those names:
        for each non-default setting the list leaves out, save_model warns, and on load that setting is taken from
        `mlp_defaults` (or its built-in fallback), else scikit-learn's default (random_state comes back as 42).
        `hidden_layer_sizes` and `activation` are always saved, and `warm_start` is always restored as True.
        It must be a list: any other type raises TypeError, at save_model time (not at construction).
 
    - **mlp_defaults** : dict, or None (default)
        MLPClassifier only, used when a memory is loaded: the value for any setting the memory did not store (an
        omitted `hyper_setup` entry, or a memory saved by an older version). A stored value always wins. None uses the
        built-in {max_iter: 1000, alpha: 1e-3, early_stopping: True, n_iter_no_change: 20}. A dict REPLACES those
        values instead of adding to them, and {} means "none" (scikit-learn's defaults). Names the installed
        scikit-learn does not know are ignored. With hyper_setup=None it has no effect on new memories.
 
    - **linear_hyper** : list of str, or None (default)
        LinearRegression and Ridge only. Same rules as hyper_setup (None = save everything, a list = only those names
        and a warning for each non-default setting left out; omitted settings load as scikit-learn's defaults).
        Not used by LogisticRegression, which always saves every setting.
 
    - **sgd_avg_state** : tuple of str, or None (default)
        SGDClassifier and SGDRegressor trained with average=True/int keep their running average in private
        scikit-learn attributes. These are the attribute names saved (and set again on load) so that update()
        continues the average. None means ("_standard_coef", "_standard_intercept", "_average_coef",
        "_average_intercept"). Change it only if a scikit-learn release renames them: a name the model does not have
        raises AttributeError at save_model. The block is only written when the model has `_average_coef`, so models
        without averaging are unaffected.
 
    - **sgd_hyper** : list of str, or None (default)
        SGDClassifier and SGDRegressor only. Same rules as linear_hyper.
 
    - **sample_rows** : int >= 10, or None; default 5000
        How many rows of training data each memory keeps for similarity matching (load_model(require_exact=False)): a
        deterministic subsample, the same rows of X and Y. It only shrinks the stored sample. Exact matching hashes
        ALL rows, so it is unaffected, and the saved x_shape still shows the full shape. None keeps every row. Below
        10, similarity matching can never succeed (the score is 0.0). Measured on same-distribution data at the default
        threshold of 0.9, a stored sample of 10 rows is recognised 97% of the time, 25 rows 98.8%, 100 rows 99.9% and
        200 rows 99.98%. Fewer rows also means a smaller file (3-column data: 21 KB with 900 rows, 2.8 KB with 100)
        and less of your data stored.
 
    - **blob_key** : str, bytes, or None (default)
        Secret that signs pickled model blobs, which only RandomForestClassifier uses (every other model is stored
        as JSON and needs no key). The signature is checked before anything is unpickled, so a blob that was changed or
        moved fails with load_model status 'untrusted_blob'. A str is UTF-8 encoded. The key is looked up in this
        order: blob_key, the environment variable MODEL_MEMORY_KEY, the file "<database file>.key" (created
        with owner-only permissions the first time a blob is saved if neither of the other two exists; a load never
        creates it). The key is never stored in the database. Changing it makes older blobs fail verification.
 
    - **trust_blobs** : bool, default False
        True loads pickled blobs WITHOUT checking a signature, including unsigned ones from older versions. A warning
        is issued at construction. Use it only for a database nobody else can write to.
 
- **register(model_instance, model_name)**: model_instance MLPClassifier, LinearRegression (without ()), model_name is a str. This function is used to register a model with the respective model_name.
- **init_db(path_to_db)**: path_to_db = path to where database is inside user computer. This function is used to initialize a single SQlite database inside the user computer automatically.
- **load_model(X, y, like=model_chosen**: X, y are user samples, like = model instance and params inside MODEL dict. This function is used load the saved parameters into a brand new model, where the brand new model will have an intact parameters from previous training, making it suitable for prediction. 
- **build_pipeline(saved_model, saved_imputer, saved_scaler)**: saved_model, saved_imputer, saved_scaler contains saved parameters that is loaded into Pipeline class needed for training and predictions.
- **update(loaded_pipeline, X_train, y_train)**: loaded_pipeline = a Pipeline class that contains a single model that contains a loaded parameters from previous load_model(). X_train and y_train are split samples from train_test_split()
- **new_pipeline(model)**: its function is to create a new Pipeline class if no saved model parameters are located in the database, model argument is the users model that will be placed inside Pipeline.
- **save(conn, X, y, model)**: its function is to save a model to the database, conn is the returned variable from init_db() function that is used as persistent connections toward the SQLite database you own. X, y are samples, model is users model that will be saved to the database.
- **list_memories(conn)**: its function is to list all memories of saved model parameters inside the database, conn argument is the returned variable from init_db() function.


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
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    mod.update(pipeline, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, pipeline)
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
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    mod.update(pipeline, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, pipeline)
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
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    mod.update(pipeline, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, pipeline)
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
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    mod.update(pipeline, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, pipeline)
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
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    mod.update(pipeline, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, pipeline)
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
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    mod.update(pipeline, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, pipeline)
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
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    mod.update(pipeline, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, pipeline)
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
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    mod.update(pipeline, X_train, y_train)

else:
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# ____________________________ Save Model parameters __________________________

if saved_model is None:
    mod.save_model(conn, X, y, pipeline)
else:
    print('[>] Saved model loaded, saving model is not needed')

```
