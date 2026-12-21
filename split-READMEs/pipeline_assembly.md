### Functions explanations:
- Functions that are important for initiating external memory setup:

- **register(model_instance, model_name)**: model_instance MLPClassifier, LinearRegression (without ()), model_name is a str. this function is used to register a model with the respective model_name.
- **init_db(path_to_db)**: path_to_db = path to where database is inside user computer. this function is used to initialize a single SQlite database inside the user computer automatically.
- **load_model(X, y, like=model_chosen**: X, y are user samples, like = model instance and params inside MODEL dict. this function is used load the saved parameters into a brand new model, where the brand new model will have an intact parameters from previous training, making it suitable for prediction. 
- **build_pipeline(saved_model, saved_imputer, saved_scaler)**: saved_model, saved_imputer, saved_scaler contains saved parameters that is loaded into Pipeline class needed for training and predictions.
- **update(loaded_pipeline, X_train, y_train)**: loaded_pipeline = a Pipeline class that contains a single model that contains a loaded parameters from previous load_model(). X_train and y_train are split samples from train_test_split()
- **new_pipeline(model)**: its function is to create a new Pipeline class if no saved model parameters are located in the database, model argument is the users model that will be placed inside Pipeline.
- **save(conn, X, y, model)**: its function is to save a model to the database, conn is the returned variable from init_db() function that is used as persistent connections toward the SQLite database you own. X, y are samples, model is users model that will be saved to the database.
- **list_memories(conn)**: its function is to list all memories of saved model parameters inside the database, conn argument is the returned variable from init_db() function.


### Usage documentations:
- This documentations below are explaining how to use PipelineAssembly using regular scikit-learn Pipeline and TransformedTargetRegressor that contains classification or regression model:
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
    pipeline = mod.build_pipeline(saved, imputer, scaler)   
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
    pipeline = mod.build_pipeline(saved, imputer, scaler)   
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
    pipeline = mod.build_pipeline(saved, imputer, scaler)   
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
    pipeline = mod.build_pipeline(saved, imputer, scaler)   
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
    pipeline = mod.build_pipeline(saved, imputer, scaler)   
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
    pipeline = mod.build_pipeline(saved, imputer, scaler)   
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
    pipeline = mod.build_pipeline(saved, imputer, scaler)   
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
    pipeline = mod.build_pipeline(saved, imputer, scaler)   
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
