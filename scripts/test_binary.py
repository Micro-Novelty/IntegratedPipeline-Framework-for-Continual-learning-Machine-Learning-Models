
from AbstractIntegratedModule import IntegratedPipeline
from AbstractIntegratedModule import PipelinePredictionManager
from AbstractIntegratedModule import Dense
from AbstractIntegratedModule import Transformer
from AbstractIntegratedModule import SecurityConfig
from AbstractIntegratedModule import PipelineAsyncManager
from AbstractIntegratedModule import SecurityLevel
from AbstractIntegratedModule import CohesiveAgentDeployment
from AbstractIntegratedModule import QuantConfig
import numpy as np
import pandas as pd
import asyncio
import traceback
from pathlib import Path

# pipeline_setup.py
from AbstractIntegratedModule import set_memory
from AbstractIntegratedModule import save_memory
from AbstractIntegratedModule import get_dataset
from sklearn.datasets import make_classification

# db_path is your custom initialized sqlite database name (ex: data_storage.db)
def init_setup(db_path, X, y, memory_name=None, csv=None, new_task=None, new_config=None, cols=None, port=None):
    # set_memory() is used to load the Model's Memory, csv fie for Training, task and label map using you previouslyr given X and y samples
    # new_memory argument is used to declare a new memory name if the searched memory is not present.\
    if port is None:
        port = 5001

    memory_name,label_csv, task, label_map, feature_cols, config = set_memory(db_path, X, y, new_memory=memory_name)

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
    if label_map is None and label_csv is not None:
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

    return memory_name, main_model, main_prediction, task, label_csv, label_map, qcfg, feature_cols


# handle training round
def one_train_round(memory_name, main_model, db_path, X, y, with_training=False, titles=None, rules=None, 
                task=None, label_map=None, feature_cols=None, label_csv=None, use_qat=True, qcfg=None, config=None):
    # TRAINING BLOCK: This is where you train the MLP, Transformer, and LSTM models with the specified configurations you want.

    if task == 'classification':
        # NOTE:
        # set input_dim and num_classes based on the shape of X and the number of unique labels in label_map.
        # this are important for the MLP and Transformer model to know how many input features and output classes it has to handle.
        input_dim = X.shape[1] if X.ndim > 1 else 1
        num_classes = max(len(label_map), int(np.max(y)) + 1)

        main_model.initialize_mlp_model(titles=titles, rules=rules, label_map=label_map, input_dim=input_dim, output_dim=num_classes, hidden_layers=[12, 17, 35], use_qat=use_qat, qcfg=qcfg)

        # vocab size set to 1 if titles and rules are None.
        main_model.initialize_transformer_model(titles=titles, rules=rules, label_map=label_map, vocab_size=1, num_classes=num_classes, d_model=64, n_heads=4, n_features=None,
                                                        attn_dropout=0.1, ffn_dropout=0.05, weight_decay=1e-2, task=task)
        main_model.initialize_lstm_model(input_size=1, hidden_size=32, output_size=1, dropout_rate=0.1, seed=42)

        # Memory Loading Block: This is where you load the model memory if you have previously saved it, this will allow you to continue training or prediction from where you left off.
        # This function will automatically adds the loaded weights to the current model, so you can continue training or prediction without losing any progress.
        memory_loaded, lstm_weights, transformer_weights, mlp_weights, = main_model.load_model_memory()

        if not memory_loaded and with_training:
            main_model.train_mlp_model(titles=titles, rules=rules, label_map=label_map, X=X, y=y, task=task, train_epochs=500, momentum=0.9, lr=0.01)
            main_model.train_transformer(titles=titles, rules=rules, label_map=label_map, X=X, y=y,  task=task, d_model=64, train_epochs=10, 
                                            mode='dynamic_backward', lr=0.5, batch_size=4)
            main_model.train_lstm(titles=titles, rules=rules, label_map=label_map, raw_X=X, raw_Y=y, n_train=0.8, n_display=5, train_epochs=10, lr=0.1)

            # save memory right after training to your custom initialized database: (ex: to your data_storage.db)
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

        if not memory_loaded and with_training:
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


def predict(main_prediction, X, y, titles=None, rules=None, label_map=None):
    results, chosen_label, confidence = main_prediction.advanced_prediction_method(
    titles=None, label_map=label_map, rules=None, # titles and rules can be set to None (Optional samples), but label_map must NOT be None.
        X=X, y=y, # you could create your own X and y samples and put it here (Optional, y sample must already be one hot encoded first).
        top_k=3, batch_size=4)

    return results, chosen_label, confidence


def train_run(db_path, X, y, task, pred_config=None, label_csv=None, feature_cols=None, 
            new_memory=None, with_training=True, port=None):
    memory_name, main_model, main_prediction, task, label_csv, label_map, qcfg, feature_cols = init_setup(db_path, X, y, memory_name=new_memory, csv=label_csv, new_task=task, new_config=pred_config, cols=feature_cols, port=port)

    one_train_round(memory_name, main_model, db_path, X, y, with_training,
        task=task, label_map=label_map, feature_cols=feature_cols, label_csv=label_csv, use_qat=True, qcfg=qcfg, config=pred_config)
    return main_prediction, main_model


def one_run(db_path, X, y, task=None, pred_config=None, label_csv=None, feature_cols=None, 
            new_memory=None, with_training=True, port=None):
    memory_name, main_model, main_prediction, task, label_csv, label_map, qcfg, feature_cols = init_setup(db_path, X, y, memory_name=new_memory, csv=label_csv, new_task=task, new_config=pred_config, cols=feature_cols, port=port)
    one_train_round(memory_name, main_model, db_path, X, y, with_training,
        task=task, label_map=label_map, feature_cols=feature_cols, label_csv=label_csv, use_qat=True, qcfg=qcfg, config=pred_config)

    results, chosen_label, confidence = predict(main_prediction, X, y, label_map=label_map)

    return results, chosen_label, confidence

# ================== Continual learning setup for kNN Transformer (OPTIONAL, can be removed) =======================
def knn_transformer_round(memory_name, main_prediction, db_path, X, y, with_training=False, titles=None, rules=None, 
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
        if not loaded and with_training:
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
        if not loaded and with_training:
            losses, accs, _ = main_prediction.knn_forward_inference(X, y,
            label_map=label_map, # Label map can be safely set to None during Training phase.
            training=True, train_epochs=10, task='regression', batch_size=64,
            train_mode='dynamic_backward', lr=0.1) # for Training kNN Transformer only

            # save memory right after training to your custom initialized database: (ex: to your data_storage.db)
            save_memory(db_path, memory_name, label_csv, X, y, task, label_map, feature_cols=feature_cols, config=config)
            main_prediction.save_memory_head_setup(memory_name) # This function saves the Per-Head memory setup inside KNNAugmentedTransformer class to the the same database (activity_log.db) so it can be retrieved as Retrievable Memory later.

    else:
        print('[>] Invalid task name')


def knn_train_run(db_path, X, y, task, pred_config=None, label_csv=None, feature_cols=None, new_memory=None, with_training=True):
    memory_name, main_model, main_prediction, task, label_csv, label_map, qcfg, feature_cols = init_setup(db_path, X, y, memory_name=new_memory, csv=label_csv, new_task=task, new_config=pred_config, cols=feature_cols)

    knn_transformer_round(memory_name, main_prediction, db_path, X, y, with_training,
       task=task, label_map=label_map, feature_cols=feature_cols, label_csv=label_csv, use_qat=True, qcfg=qcfg, config=pred_config)

    return main_prediction, label_map


def knn_predict_run(main_prediction, X, y, label_map=None):
    transformer_probs, attn_weights, prediction = main_prediction.knn_forward_inference(X, y,
    label_map=label_map, # Label map can be inserted in here, or you Can set this to None,
                        # if set to None this function will only returns Transformer prob and attn_weights.
    task='classification', training=False)


# Load dataset (Change to Your own dataset here, just make sure to change the column names and features accordingly)
df = pd.read_csv("PJME_hourly.csv", parse_dates=["Datetime"], index_col="Datetime")
df = df.sort_index()
daily = df.resample("D").sum()


# calender features (day of week, month, is weekend) (suit to what your dataset actually has)
daily["dayofweek"] = daily.index.dayofweek     # 0=Senin, 6=Minggu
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

X, y, config = get_dataset(daily, feature_cols, target_col_name="PJME_MW",
                                      window_size=30, horizon=8)

s_X, s_y = make_classification(
    n_samples=500,  # Number of data points
    n_features=5,  # Total features
    n_informative=3,  # Useful features
    n_redundant=2,  # Redundant linear features
    n_classes=2,  # Binary classification (0 or 1)
    random_state=42,  # For reproducibility
)

f_db_path = 'storage_holder.db'
mode = 'train_run'


if mode == 'one_run':
    results, chosen_label, confidence = one_run(f_db_path, s_X, s_y, task='classification', pred_config=None, 
                                            label_csv='ManualsTraining.txt', feature_cols=None)
    results, chosen_label, confidence = one_run(f_db_path, X, y, task='regression', pred_config=config, 
                                label_csv=None, feature_cols=feature_cols)
else:
    class_main, class_model = train_run(f_db_path, s_X, s_y, task='classification', pred_config=None, 
                                            label_csv='ManualsTraining.txt', feature_cols=None, port=5000)
    reg_main, reg_model = train_run(f_db_path, X, y, task='regression', pred_config=config, 
                                label_csv=None, feature_cols=feature_cols, port=5008)

    sec_class_main, sec_class_model = train_run(f_db_path, s_X, s_y, task='classification', pred_config=None, 
                                            label_csv='ManualsTraining.txt', feature_cols=None, port=5009)
    sec_reg_main, sec_reg_model = train_run(f_db_path, X, y, task='regression', pred_config=config, 
                                label_csv=None, feature_cols=feature_cols, port=5007)

    results, chosen_label, confidence = one_run(f_db_path, s_X, s_y, with_training=False)
    results, chosen_label, confidence = one_run(f_db_path, X, y, with_training=False)


# ==== Use pipeline_setup.py continual learning workflow ======
 # = for classification:
 # use any X and y for classification (plus label map using label_csv)
main_prediction, label_map = knn_train_run(f_db_path, s_X, s_y, task='classification', pred_config=config, 
                                 label_csv="ManualsTraining.txt", feature_cols=None)

knn_predict_run(main_prediction, s_X, s_y, label_map=label_map)

 # for regression:
 # use the previous example of regression sample (PJME_MW Sample).
 # label_map is None for regression sample, labels for prediction will use prediction config              
main_prediction, sec_label_map = knn_train_run(f_db_path, X, y, task='regression', pred_config=config, 
                                 label_csv=None, feature_cols=feature_cols)
knn_predict_run(main_prediction, X, y, label_map=None)


test_titles = [
    ("Opening Thesis.docx", "slight_work"),
    ("Watching YouTube and Google Chrome", "distracted"),
    ("Watching Slack", "communication"),
    ("Programming in Visual Studio Code", "focused_work"),
    ("Watching netflix.com - Chrome", "break"),
    ]

rules = [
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
    ]

# SECURITY BLOCK: This is where you set up the security configurations for the PipelineAsyncManager, this will allow you to control the access to the model and its predictions.
# change this api key into a more secure and complex key, this will be used for authentication when you want to do asynchronous predictions with the model.
api_key = 'my-ultra-safe-secret-key-for-authentication'

# max_text_length: the maximum length of the text you want to allow for prediction, in this case we use 10000 (changeable).
# max_queue_size: the maximum number of requests you want to allow in the queue, in this case we use 100 (changeable).
# rate_limit_requests: the maximum number of requests you want to allow per minute, in this case we use 60 (changeable).
# require_api_key: whether to require an API key for prediction or not, in this case we use True for safety (changeable).

config = SecurityConfig(
      max_text_length=10000,
      max_queue_size=100,
      rate_limit_requests=60,  # 60 per minute
      require_api_key=True,
      max_pending_tasks=50,
      request_timeout=30.0,

      # Start with no IP restrictions, add via admin API
      allowed_ips=[],
      blocklisted_ips=[],
      require_bootstrap_auth = False
   )

# NOTE:
# Asynchronous Prediction Block: This is where you set up the PipelineAsyncManager for asynchronous predictions, this will allow you to make predictions without blocking the main thread and allows you to handle multiple requests concurrently.
# pass the PipelinePredictionManager of yours (main_prediction in this case), and the IntegratedPipeline of yours (here its main_model), 
# the SecurityConfig as config, and the api_key as api_key, and the max_workers of 4, more worker, means more concurrent requests (changeable), 
# the task_timeout as 30 (changeable), and the max_retries as 3 (changeable).
sec_memory_name = 'agent-2'
sec_main_model = IntegratedPipeline(
   memory_name=sec_memory_name,  # memory name for the AI you already initialized
   use_async=True, # local asynchronous prediction is permitted, if not PipelineAsyncManager wont start asynchronous prediction.
   agent_port=5002, # this port is used to set AgentDistributedInference server (optional)
   ssl_cert_file=None, ssl_key_file=None,# provide your cert_file path or key_file path (optional)
   ssl_context=None, # used by the Agent server. (optional)
   client_ssl_context=None # used by the client. (optional)
   ) 


sec_main_prediction = PipelinePredictionManager(
   sec_main_model, # your initialized pipeline
   label_csv=None, 
   # your filename that contains the csv and contains the CSV format.
   # the Agent will automatically searched the nearby folder like: downloads, data, and desktop folder.
   target_title='window_title', label='label')


sec_main_model.initialize_mlp_model(titles=test_titles, rules=rules, label_map=label_map, input_dim=None, output_dim=None, hidden_layers=[12, 17, 35], use_qat=False, qcfg=None)

sec_main_model.initialize_transformer_model(titles=test_titles, rules=rules, label_map=label_map, vocab_size=1, num_classes=None, d_model=128, n_heads=4, n_features=None,
                                                attn_dropout=0.1, ffn_dropout=0.05, weight_decay=1e-4, task='classification')

sec_main_model.train_lstm(titles=test_titles, rules=rules, label_map=label_map, raw_X=s_X, raw_Y=s_y, n_train=0.8, n_display=5, train_epochs=10, lr=0.1)
sec_main_model.train_mlp_model(titles=test_titles, rules=rules, label_map=label_map, X=s_X, y=s_y, task='classification', train_epochs=500, momentum=0.9, lr=0.01)
sec_main_model.train_transformer(titles=test_titles, rules=rules, label_map=label_map, X=s_X, y=s_y,  task='classification', d_model=128, train_epochs=10, 
                                    mode='fixed_backward', lr=0.5, batch_size=4)
sec_main_model.train_lstm(titles=test_titles, rules=rules, label_map=label_map, raw_X=s_X, raw_Y=s_y, n_train=0.8, n_display=5, train_epochs=10, lr=0.1)


wrapper = PipelineAsyncManager(sec_main_model, 
         sec_main_prediction, 
         config=config, 
         state_file=None, 
         security_level=SecurityLevel.PRODUCTION,
         api_key=api_key, 
         max_workers=4, 
         task_timeout=30, 
         max_retries=3 )

# NOTE:
# start the PipelineAsyncManager event loop, this will start the asynchronous prediction event loop and allow you to make predictions without blocking the main thread.
# set method to 'Transformer_included' if you want to use the Transformer model for prediction (Only one option, not changeable).
# set bootstrap_token to None if you don't want to use bootstrap authentication, otherwise set it to your own bootstrap token (changeable).
wrapper.start(method='Transformer_included', bootstrap_token=None)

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

payloads = {'test_titles': test_titles, 'label_map': label_map, 'rules': rules, 'use_transformer': True}
async_predict = wrapper.prediction_method(payloads, s_X, y_samples=s_y, chunk_size=1000,
                 max_predictions=3, task="auto", timeout=1000,
                 api_key=api_key, client_ip=None, overall_timeout=20000,
                 stop_on_error=False)

print(f'[=] Results: {async_predict}')


# Peer-to-Peer (P2P) Deployment Block: This is where you set up the CohesiveAgentDeployment for peer-to-peer deployment, this will allow you to deploy the model on multiple agents and allows them to communicate with each other for distributed inference.

# NOTE:
# secret_key: this is the secret key you want to use for authentication between agents, in
# filename: this is the filename you want the model to access, in this case we use 'ManualsTraining.txt' (changeable).
# timeout: this is the timeout you want to use for the prediction, in this case we set it to 20000 seconds (changeable).
# agent_1_id: this is the agent id you want to use for the first agent, in this case we use 'ID-01' (changeable).
# agent_2_id: this is the agent id you want to use for the second agent, in this case we use 'ID-02' (changeable).
secret_key = 'my-ultra-safe-secret-key-for-authentication'
filename = 'ManualsTraining.txt'
agent_1_id = 'ID-01'
agent_2_id = 'ID-02'


# function must be 'async' to use the await syntaxes below:
async def agent_test(task='classification', x=None, y=None, titles=None, rules=None, label_map=None, main_prediction=None, main_model=None, sec_model=None):

    # NOTE:
    # shared_auth_token : the secret_key you have alread made
    # trusted networks is a list (must be list), that contain allowed IPs for networking.
    # pass IntegratedPipeline (here its main_model), and PipelinePredictionManager (here its main_prediction).
    # agent memory_name can be anything you want.
    # pass target_titles and label_name (matches the target_title you used during loading your label_map inside your .txt file.)

    # enable_peers : allow an agent to communicate with other agent.
    # security_level:
        # PRODUCTION: secure for P2P networking,
        # DEVELOPMENT: not-secure for P2P networking
    main_model.timeout = 20000
    sec_model.timeout = 20000

    # Agent 1 - Primary (Port 5555)
    agent1 = CohesiveAgentDeployment(
        pipeline=main_model,
        memory_name="agent_primary",
        filename=filename,
        target_title='window_title',
        label_name='label',
        security_level="DEVELOPMENT",
        enable_peers=True,
        trusted_networks=['127.0.0.1/32', '192.168.1.0/24'],
        peer_discovery_port=8001,
        shared_auth_token=secret_key,
        predict_manager=main_prediction
    )

    # Agent 2 - Secondary (Port 5556)
    # same integratedpipeline model and main_prediction model, or you can set a different/second IntegratedPipeline and PipelinePredictionManager here (Changeable).
    agent2 = CohesiveAgentDeployment(
        pipeline=sec_model,
        memory_name="agent_secondary",
        filename=filename,
        target_title='window_title',
        label_name='label',
        security_level="DEVELOPMENT",
        enable_peers=True,
        trusted_networks=['127.0.0.1/32', '192.168.1.0/24'],
        peer_discovery_port=8002,
        shared_auth_token=secret_key,
        predict_manager=main_prediction
    )

    try:
        # Start both agents
        print("\n🚀 Starting Agent 1...")
        await agent1.start()
        print("✅ Agent 1 started on port 5555")

        print("\n🚀 Starting Agent 2...")

        await agent2.start()
        print("✅ Agent 2 started on port 5556")

        # Give servers time to fully bind.
        await asyncio.sleep(2)

        # Get API keys
        api_key = agent1.get_api_key()
        print(f"\n🔑 Using API Key: {api_key[:20]}...")

        # first payload for agent-1:
        payloads_1 = {"test_titles": titles, "label_map": label_map, "rules": rules, "X":x, "y":y, "use_transformer": True, "agent_id": agent_1_id}
        # second payload for agent-2:
        payloads_2 = {"test_titles": titles, "label_map": label_map, "rules": rules, "X":x, "y":y, "use_transformer": True, "agent_id": agent_2_id}

        # NOTE:
        # daily: is the dataframe/dataset you have loaded, if its present meaning You can use it in P2P using this setup for regression prediction:
        if daily is not None and task == 'regression':
            regression_payload = {
                'context': daily,
                'feature_columns': feature_cols,
                'target_col_name': 'PJME_MW',
                'window_size': 30,
                'horizon': 1
                }

        else:
            print('Regression payload is not initialized')
            # set to None for classification tasks.
            regression_payload = None

        # Make prediction with peer ensemble
        # Peer Connection will be ensured successfull during P2P search. 
        result = await agent1.multi_modal_peer_ensemble_prediction(
            payloads=payloads_1,
            api_key=api_key,
            method='advanced',
            disable_sync=True,
            regression_payload=regression_payload
        )

        result2 = await agent2.multi_modal_peer_ensemble_prediction(
            payloads=payloads_2,
            api_key=api_key,
            method='advanced',
            disable_sync=True,
            regression_payload=regression_payload
        ) 

        print(f"\n📊 Ensemble Result for Agent 1:")
        print(f"   Prediction: {result.get('prediction', 'N/A')}")
        print(f"   Confidence: {result.get('confidence', 0):.2%}")

        print(f"   Second Prediction: {result2.get('prediction', 'N/A')}")
        print(f"   Second Confidence: {result2.get('confidence', 0):.2%}")

        # Keep running briefly.
        print("\n⏳ Cluster stable. Waiting 30 seconds before shutdown...")
        await asyncio.sleep(30)
        agent1._peer_agent.stop_server()
        agent2._peer_agent.stop_server()

    except Exception as e:
        print(f"\n❌ Error in cluster: {e}")
        traceback.print_exc()

    # NOTE: shutdown is important for each agent. (IMPORTANT)
    print("\n🛑 Shutting down cluster...")
    await agent1.shutdown()
    await agent2.shutdown()
    print("✅ Cluster shutdown complete")


# Initiate agent_test
asyncio.run(agent_test(task='classification', x=s_X, y=s_y, titles=test_titles, rules=rules, label_map=label_map, 
                       main_prediction=class_main, main_model=class_model, sec_model=sec_class_model))
asyncio.run(agent_test(task='regression', x=X, y=y, main_prediction=reg_main, main_model=reg_model, sec_model=sec_reg_model))

# Step 2
from AbstractIntegratedModule import PipelineAsyncManager
from AbstractIntegratedModule import SecurityConfig
from AbstractIntegratedModule import SecurityLevel

# NOTE:
# All the three Models (MLP, Transformer, LSTM MUST be Initialized, Trained before initiating Asynchronous Prediction, the Initialization workflow can be seen above.)
# Replace the regular advanced_prediction_method() with this asynchronous setups:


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
async_manager = PipelineAsyncManager(class_model, 
        class_main, # your previous initialized PipelinePredictionManager
        config=security_config, 
        state_file=None, # state file is used to load known security logs ex: ip used, ip blacklisted, etc.
        security_level=SecurityLevel.PRODUCTION, # production level security initiated
        api_key=secret_key,  #set secret key you initialized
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

payloads = {'test_titles': test_titles, 'label_map': label_map, 'rules': rules, 'use_transformer': True}
async_predict = wrapper.prediction_method(payloads, s_X, y_samples=s_y, chunk_size=1000,
                 max_predictions=3, task="auto", timeout=1000,
                 api_key=api_key, client_ip=None, overall_timeout=20000,
                 stop_on_error=False)

print(f'[=] Results: {async_predict}')


# NOTE: This function below MUST require test_titles or titles, label_map and example rules:
print('[==] Initiating advanced batch prediction')
predicted_output = async_manager.advanced_batch_prediction(test_titles, label_map, rules, 
X=None, y=None, # provide your initialized X and y samples (Also Optional, can be set to None)
api_key=secret_key, client_ip=None) # you can add client_ip to provide a robust authentication paired with secret_key
# for better and faster advanced prediction when using titles and rules, consider using advanced batch prediction like in the above example


from AbstractIntegratedModule import train_snn_network
from AbstractIntegratedModule import snn_predict
from AbstractIntegratedModule import initialize_snn_network

# if your X samples (for regression and classification) has large values, consider re-scaling your X samples to lower range to [-1, 1] to prevent Exploding gradients.
# X = main_model._safe_to_2d_float(X) if your X samples has len(shape) > 2

# n_hidden and seed can be changed and flexible.
# X, y, and label map is a must samples to pass.
titles, _, class_label_map = class_main.load_labels_from_csv("ManualsTraining.txt", "window_title", "label")


def init_snn_setup(X, y, label_map=None, seed=0, n_hidden=32):
	net, hidden_layer, utility = initialize_snn_network(X, y, label_map, n_hidden=64, seed=42)
	return net, hidden_layer, utility
	
net, hidden_layer, utility = init_snn_setup(X, y, label_map=None, n_hidden=64)
class_net, class_hidden_layer, class_utility = init_snn_setup(s_X, s_y, label_map=label_map, n_hidden=64)
	
class_encoder, class_net, reports, warnings = train_snn_network(X=s_X, y=s_y, epochs=50,
      net=class_net, hidden_layer=class_hidden_layer, task=None, # pass your net, hidden_layer and task (can be classification and regression)
      batch_size=32, n_steps=20, # n number of steps for Input encoding for Noise robustness, higher steps, higher robustness from Noise.
      n_hidden=64, lr=2e-3,  # pass hidden layers (n_hidden) for the SNN Network (n_hidden must match the previous initialized n_hidden), and learning rate for the SNN network.
      pretrain_steps=200, unsupervised_stdp=True, jepa_pretrain_enabled=True# pretrain steps can be set to 0 if unsupervised_std is set to False (This is for STDP Unsupervised leearning for the SNN before BPTT Training in order to shape better Weights)
      )

encoder, net, reports, warnings = train_snn_network(X=X, y=y, epochs=50,
      net=net, hidden_layer=hidden_layer, task=None, # pass your net, hidden_layer and task (can be classification and regression)
      batch_size=32, n_steps=20, # n number of steps for Input encoding for Noise robustness, higher steps, higher robustness from Noise.
      n_hidden=64, lr=2e-3,  # pass hidden layers (n_hidden) for the SNN Network (n_hidden must match the previous initialized n_hidden), and learning rate for the SNN network.
      pretrain_steps=200, unsupervised_stdp=True, jepa_pretrain_enabled=True # pretrain steps can be set to 0 if unsupervised_std is set to False (This is for STDP Unsupervised leearning for the SNN before BPTT Training in order to shape better Weights)
      )

# This function already includes diagnostic modules for the Whole SNN network to give you a Clearer picture of the SNN Condition before Prediction.
# Very High Dead neurons is a sign of Bad development, consider to Increase hidden layers or learning rate in order for the Model to improve.

# x must be a two dimensional sample, if X.ndim > 2, consider reshaping the X to be a 2D sample safely.
class_results = snn_predict(X=s_X, y=s_y, task='classification', label_map=class_label_map, encoder=class_encoder, net=class_net)
results = snn_predict(X=X, y=y, task='regression', label_map=sec_label_map, encoder=encoder, net=net)

print('[>] Regression Results: ', results)
print('[>] Classification results:', class_results)


# ------------------- PIPELINE ASSEMBLY ---------------
import os
import numpy as np
import pandas as pd
import joblib
import sklearn
import sqlite3
import sys
import json
import io
import warnings
import secrets
import random
from dataclasses import dataclass, field
from typing import Callable
import difflib
import hmac
import hashlib
from functools import partial
from contextlib import closing, contextmanager
from scipy.stats import wasserstein_distance

from sklearn.model_selection import train_test_split, GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder
from sklearn.datasets import load_diabetes
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.validation import check_is_fitted

from sklearn.datasets import load_wine, load_digits
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from dataclasses import field
from sklearn.utils.class_weight import compute_class_weight
from sklearn.dummy import DummyRegressor
from sklearn.compose import TransformedTargetRegressor, ColumnTransformer
from sklearn.linear_model import SGDClassifier, LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, f1_score


from AbstractIntegratedModule import PipelineAssembly
from AbstractIntegratedModule import calculate_early_stopping

        
# ---------------------------------------------------------------- 1. Load data
sample = 'wine'
chosen_model = "random_forest"
task = 'classification'
categorical = ["Pregnancies", "Glucose"]
cv_folds = KFold(n_splits=5, shuffle=True, random_state=42)
class_names = None
    

# ------------------------------ sample setups ------------------------
def make(model, scale=True):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps + [("model", model)])
    
if sample == 'wine':
    wine = load_wine(as_frame=True)
    X = wine.data                      # DataFrame, 13 numeric columns
    y = wine.target                    # 0, 1, 2 (integers)
    class_names = list(wine.target_names)

    print(X.shape)                    # (178, 13)
    print(X.head(), "\n")
    print("Class balance:\n", y.value_counts(normalize=True).sort_index(), "\n")

    # This dataset has no missing values, but a guard is cheap and catches
    # problems early if you swap in another dataset later.
    assert np.isfinite(X.to_numpy()).all(), "X contains NaN or inf"

    # Features live on very different scales (Proline ~ 1000, Hue ~ 1),
    # which is exactly why scaling matters for an MLP.
    print(X.describe().loc[["mean", "std"]].round(2).T, "\n")

    # ------------------------------------------------------------ 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
elif sample == 'diabetes':
    # ---------- diabetes --------------
    class_names = ["No diabetes", "Diabetes"]

    COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
           "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]

    URL = ("https://raw.githubusercontent.com/jbrownlee/Datasets/"
       "master/pima-indians-diabetes.data.csv")

    df = pd.read_csv(URL, header=None, names=COLUMNS)
    print(df.shape)   # expect (768, 9)
    print(df.head(), "\n")
    print("Class balance:\n", df["Outcome"].value_counts(normalize=True), "\n")

    # In this dataset, 0 is impossible for these columns -> it really means "missing"
    cols_with_hidden_nan = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[cols_with_hidden_nan] = df[cols_with_hidden_nan].replace(0, np.nan)

    X = df.drop(columns="Outcome")
    y = df["Outcome"]

    # ------------------------------------------------------------ 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
    )
elif sample == 'breast_cancer':
    data = load_breast_cancer(as_frame=True)
    X = data.data                      # DataFrame, 30 numeric columns
    y = data.target                    # 0 = malignant, 1 = benign
    class_names = list(data.target_names)          # ['malignant', 'benign']
 
    print(X.shape)                     # (569, 30)
    print("Classes:", dict(zip(range(2), class_names)))
    print("Class balance:\n", y.value_counts(normalize=True).sort_index(), "\n")
    
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

elif sample == 'progression':
    data = load_diabetes(as_frame=True, scaled=False)
    X, y = data.data, data.target
    print(X.shape, "| NaN cells:", int(X.isna().sum().sum()))
    print(f"Target: min {y.min():.0f} | median {y.median():.0f} | max {y.max():.0f}")
    print("Spread of each column (std):", X.std().round(1).to_dict())
     
    corr = X.corr().abs().where(~np.eye(X.shape[1], dtype=bool))
    top = corr.unstack().dropna().sort_values(ascending=False)
    top = top[~top.index.map(lambda ab: ab[0] > ab[1])].head(3)       # each pair once
    print("Most correlated feature pairs:", {f"{a}-{b}": round(v, 2) for (a, b), v in top.items()}, "\n")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
elif sample == 'diamond_cost':
    URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv"
    df = pd.read_csv(URL)
     
    # cut / color / clarity are text categories. They need a OneHotEncoder, which is outside
    # this lesson (and outside what your memory system stores), so only the 6 numbers are used.
    features = ["carat", "depth", "table", "x", "y", "z"]
    X = df[features].copy()
    y = df["price"].astype(float)
     
    # x, y, z are physical sizes in millimetres: a 0 is impossible, so it means "missing"
    # (the same trick as the Pima data). The imputer in the pipeline will fill them.
    zeros = {c: int((X[c] == 0).sum()) for c in ["x", "y", "z"]}
    X[["x", "y", "z"]] = X[["x", "y", "z"]].replace(0, np.nan)
    print(X.shape, "| impossible zeros turned into NaN:", zeros)
    print(f"Rows with a diamond wider than 30 mm (data errors): {int((X['y'] > 30).sum())} "
          f"-> a handful of bad rows among {len(X):,}")
    print(f"Price: min ${y.min():,.0f} | median ${y.median():,.0f} | mean ${y.mean():,.0f} | "
          f"max ${y.max():,.0f} | skew {y.skew():.2f}")
    print(f"carat vs x correlation: {X['carat'].corr(X['x']):.3f} (the size columns say nearly the same thing)\n")
     
    # ------------------------------------------------------------ 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    cv_folds = KFold(n_splits=5, shuffle=True, random_state=42)
    
elif sample == 'pixels':
    digits = load_digits(as_frame=True)
    X, y = digits.data, digits.target                    # X: DataFrame of 64 pixel columns
    print(X.shape, "| NaN cells:", int(X.isna().sum().sum()))
    print("Pixel values run from", int(X.min().min()), "to", int(X.max().max()),
          "| columns that are always 0:", int((X.std() == 0).sum()))
    print("Samples per digit:", y.value_counts().sort_index().to_dict(), "\n")
    
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
     
elif sample == 'california_housing':
    URL = ("https://raw.githubusercontent.com/ageron/handson-ml2/"
       "master/datasets/housing/housing.csv")
    df = pd.read_csv(URL)
     
    # `ocean_proximity` is text (categories). Handling it needs a OneHotEncoder, which
    # is outside this lesson (and outside what your memory system stores), so we use
    # the 8 numeric columns only.
    df = df.drop(columns="ocean_proximity")
     
    TARGET = "median_house_value"
    X = df.drop(columns=TARGET)
    y = df[TARGET]
     
    print(X.shape, "| NaN cells:", int(X.isna().sum().sum()), "->", X.isna().sum()[X.isna().sum() > 0].to_dict())
    print(f"Target: min {y.min():,.0f} | median {y.median():,.0f} | max {y.max():,.0f}")
    cap = y.max()
    print(f"[>] Rows stuck at the maximum ({cap:,.0f}): {(y >= cap).sum()} ({(y >= cap).mean():.1%}) "
          "-> the data was capped, so true prices above it are unknown\n")
     
    # ------------------------------------------------------------ 2. Train/test split
    # No stratify= for a continuous target.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
else:
    raise ValueError('[>] Invalid option.')

# ------------------------------------------------------------------ 3. Pipeline builds and user setups
setup = ["alpha", "learning_rate_init", "max_iter", "early_stopping",
                  "n_iter_no_change", "random_state", "verbose"]
lin_hyper = ["fit_intercept", "positive", "copy_X", "n_jobs", "tol"]
defaults = dict(max_iter=1000, alpha=1e-3, early_stopping=True, n_iter_no_change=20)
f1_name = "f1" if y_train.nunique() == 2 else "f1_macro"
if chosen_model == 'mlp':
    stopping = calculate_early_stopping(X_train, y_train)
    
CLASS_MODELS = {                                   # the only place the name is typed
    "mlp": lambda: MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000,
                                 early_stopping=stopping, n_iter_no_change=20, random_state=42, verbose=True),
    "logistic_regression": lambda: LogisticRegression(max_iter=20000, tol=1e-3, random_state=42),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, oob_score=True,random_state=42, n_jobs=-1, max_depth=15),
    "sgd": lambda: SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-3, random_state=42),
}
REG_MODELS = {
    "linear_regression": lambda: LinearRegression(),
    "ridge": lambda: Ridge(100.0),
    "sgd_regressor": lambda: SGDRegressor(
        loss="huber",
        epsilon=1.35,
        penalty="elasticnet",
        alpha=1e-3,
        l1_ratio=0.2,
        random_state=42,
    ),
    "transformed_target_sgd": lambda: TransformedTargetRegressor(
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
    ),
    "transformed_target_ridge": lambda: TransformedTargetRegressor(
        regressor=Ridge(100.0),
        func=np.log1p,
        inverse_func=np.expm1,
        
    ),
    
}


assemble = PipelineAssembly(hyper_setup=setup, mlp_defaults=defaults, linear_hyper=lin_hyper)
assemble.register(MLPClassifier, "mlp")
assemble.register(LogisticRegression, "logistic_regression")
assemble.register(RandomForestClassifier, "random_forest", needs_preproc=False, uses_blob=True)
assemble.register(SGDClassifier, "sgd")

assemble.register(LinearRegression, "linear_regression", task="regression")
assemble.register(Ridge, 'ridge', task="regression")
assemble.register(SGDRegressor, "sgd_regressor", task="regression")
assemble.register(TransformedTargetRegressor, "transformed_target_ridge", task="regression")

MODEL_LIST = assemble.model_keys(task)

if task == "classification":
    if chosen_model not in MODEL_LIST:
        raise ValueError(f"{chosen_model!r} is not a classification model. Choose from {MODEL_LIST}. "
                         f"Regression models {assemble.model_keys('regression')} need the regression flow "
                         "(a regression dataset, R2/RMSE metrics, no predict_proba).")
                         
db_path = "WOOHOO.db"
conn = assemble.init_db(db_path)
import sqlite3
print(assemble.get_database_path(db_path))   # the exact file being opened
con = sqlite3.connect(assemble.get_database_path(db_path))
print([r[1] for r in con.execute("PRAGMA table_info(model_memory)")])

assemble.list_memories(conn)
best_model = None
best = None

if task == 'classification':
    model = CLASS_MODELS[chosen_model]()  
    no_class_factory = [k for k in MODEL_LIST if k not in CLASS_MODELS]
    if no_class_factory:                               # a model was registered but nobody told MODELS how to build it
        raise ValueError(f"registered classification models without a factory in MODELS: {no_class_factory}")
    
else:
    model = REG_MODELS[chosen_model]()
    no_reg_factory = [k for k in MODEL_LIST if k not in REG_MODELS]
    if no_reg_factory:                               # a model was registered but nobody told MODELS how to build it
        raise ValueError(f"registered regression models without a factory in MODELS: {no_reg_factory}")


    
# Imputer + scaler are fitted on training data only (no leakage).
# Scaling matters a lot for MLPs
# The scaler is fitted on training data only (no leakage).
saved, imputer, scaler = assemble.load_model(X, y, like=model)
if saved is not None:
    pipe = assemble.build_pipeline(saved, imputer, scaler)
    assemble.update(pipe, X_train, y_train)
else:
    pipe = assemble.new_pipeline(model)
    # ----------------------------------- 4. fit ---------------------------
    pipe.fit(X_train, y_train)
    
model_params = pipe.named_steps["model"].get_params()

# Option B: By index (the model is usually the last step)
model_params = pipe[-1].get_params()

print(model_params)

# ---------------------------------------------------------------- 5. Evaluate
if task != 'regression':
    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)                  # keep ALL columns
    print("Test accuracy:", round(accuracy_score(y_test, y_pred), 4))
    
    if len(pipe.classes_) == 2:
        auc = roc_auc_score(y_test, proba[:, 1])        # column 1 = classes_[1], the positive class
    else:
        auc = roc_auc_score(y_test, proba, multi_class="ovr", labels=pipe.classes_)
    print("Test ROC AUC :", round(auc, 4))
    print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
    if class_names:
        print("\n", classification_report(y_test, y_pred, target_names=class_names))

# ------------------------------------------- 6. (Optional) hyperparameter search
if chosen_model == 'mlp':
    scoring = f1_name
    refit = "f1_macro"
    param_grid = {
    "model__hidden_layer_sizes": [(16,), (32,), (32, 16), (64, 32)],
    "model__alpha": [1e-4, 1e-3, 1e-2],
    "model__learning_rate_init": [1e-3, 1e-2],
    }

    # f1_macro averages F1 over the 3 classes (plain "f1" only works for binary).

    if scoring is None or refit is None:
        advice = suggest_metrics(y_train)               # or prefer="recall", use_probabilities=True
        print(advice)  
     
        grid = GridSearchCV(pipe, param_grid, n_jobs=-1, **advice.grid_kwargs())
    else:
        grid = GridSearchCV(pipe, param_grid, cv=5,
            scoring=f1_name,
            n_jobs=-1, error_score='raise')
            
    grid.fit(X_train, y_train)
    print("Best params:", grid.best_params_)
    print("Best CV:", {f1_name})
    best_model = grid.best_estimator_
    print("Tuned test accuracy:", round(best_model.score(X_test, y_test), 4), "\n")
elif chosen_model == 'random_forest':
    param_dist = {
    "n_estimators": [200, 300, 500],
    "max_depth": [None, 4, 6, 8, 12],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2", 0.5, 1.0],
    "class_weight": [None, "balanced_subsample"],
    }
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_dist, n_iter=20, cv=5, scoring=f1_name,
        random_state=42, error_score="raise",
    )
    search.fit(X_train, y_train)
     
    print("Best params:", search.best_params_)
    print(f"Best CV {f1_name}:", round(search.best_score_, 4))
    best_model = search.best_estimator_
    print("Tuned test accuracy:", round(best_model.score(X_test, y_test), 4), "\n")
    
elif chosen_model == 'linear_regression':
    # ---------------------------------------------------------------- 5. Evaluate
    def report(name, model, X_, y_):
        pred = model.predict(X_)
        rmse = np.sqrt(mean_squared_error(y_, pred))
        print(f"{name:<22} R2 {r2_score(y_, pred):7.4f} | RMSE ${rmse:>9,.0f} | "
              f"MAE ${mean_absolute_error(y_, pred):>9,.0f}")
        return pred
     
    # A model that always predicts the training mean. R2 = 0 means "no better than that".
    baseline = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("model", DummyRegressor(strategy="mean"))]).fit(X_train, y_train)
    report("always-the-mean (test)", baseline, X_test, y_test)
    pred_test = report("linear regression (test)", pipe, X_test, y_test)
    report("linear regression (train)", pipe, X_train, y_train)
     
    # IMPORTANT: this file is sorted by location (the first rows are the Bay Area, the
    # middle ones Los Angeles...). Plain cv=5 cuts it into 5 consecutive blocks, so each
    # fold tests on a region the model never saw: R2 0.585 with folds from 0.52 to 0.69.
    # Shuffled folds mix the regions and give the honest picture (about 0.63).
    # train_test_split already shuffled for us, but cross-validation on the raw file does not.
    cv_folds = KFold(n_splits=5, shuffle=True, random_state=42)
    cv = cross_val_score(pipe, X, y, cv=cv_folds, scoring="r2")
    print("5-fold CV R2 (shuffled):", cv.round(4), "| mean =", round(cv.mean(), 4), "\n")
     
    # ------------------------------------------- 6. What did the model learn?
    # Each coefficient = change in predicted price for +1 standard deviation of that
    # feature, with the other features held fixed.
    model = pipe.named_steps["model"]
    coef = pd.Series(model.coef_, index=X.columns)
    print(f"Intercept (average predicted price): ${model.intercept_:,.0f}")
    print("Coefficients (USD per +1 std of the feature):")
    print(coef.reindex(coef.abs().sort_values(ascending=False).index).round(0).to_string(), "\n")
     
    # Features that measure nearly the same thing make coefficients unstable: the model
    # can trade weight between them, so individual signs/sizes are NOT trustworthy.
    group = ["total_rooms", "total_bedrooms", "households", "population"]
    print("Correlation inside the 'size' group (multicollinearity check):")
    print(X[group].corr().round(2).to_string(), "\n")
     
    # ------------------------------------------- 7. Residual diagnostics
    resid = y_test.to_numpy() - pred_test
    print(f"Mean residual: ${resid.mean():,.0f}  (should be close to 0)")
    print(f"Predictions below zero: {(pred_test < 0).sum()} of {len(pred_test)} "
          "(a line has no floor, a price does)")
     
    at_cap = (y_test >= cap).to_numpy()
    print(f"MAE on capped rows:     ${np.abs(resid[at_cap]).mean():,.0f}  (n={at_cap.sum()})")
    print(f"MAE on all other rows:  ${np.abs(resid[~at_cap]).mean():,.0f}  (n={(~at_cap).sum()})")
     
    # Errors that depend on the price level mean the straight line is the wrong shape.
    bins = pd.qcut(pred_test, 5, labels=["lowest 20%", "20-40%", "40-60%", "60-80%", "highest 20%"])
    by_bin = pd.DataFrame({"bin": bins, "resid": resid}).groupby("bin", observed=True)["resid"]
    print("\nMean error by predicted-price group (+ = model too low):")
    print(by_bin.mean().round(0).to_string(), "\n")
     
    # ------------------------------------------- 8. "Tuning": does regularization help?
    # LinearRegression has no hyperparameters that matter (fit_intercept, positive).
    # The real question is whether penalizing large coefficients (Ridge = shrink,
    # Lasso = shrink + drop features, ElasticNet = mix) beats plain least squares.
    # The grid swaps the whole final step.
    param_grid = [
        {"model": [LinearRegression()], "model__positive": [False, True]},
        {"model": [Ridge()], "model__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
        {"model": [Lasso(max_iter=20000)], "model__alpha": [0.001, 0.01, 0.1, 1, 10]},
        {"model": [ElasticNet(max_iter=20000)], "model__alpha": [0.001, 0.01, 0.1, 1],
         "model__l1_ratio": [0.2, 0.5, 0.8]},
    ]
    grid = GridSearchCV(pipe, param_grid, cv=cv_folds, scoring="r2", n_jobs=-1, error_score="raise")
    grid.fit(X_train, y_train)
     
    res = pd.DataFrame(grid.cv_results_)
    res["family"] = res["param_model"].map(lambda m: type(m).__name__)
    best_per_family = res.loc[res.groupby("family")["mean_test_score"].idxmax()]
    print("Best cross-validated R2 per model family:")
    print(best_per_family[["family", "mean_test_score", "std_test_score"]]
          .sort_values("mean_test_score", ascending=False).round(4).to_string(index=False))
    print("\nWinner:", type(grid.best_params_["model"]).__name__,
          {k: v for k, v in grid.best_params_.items() if k != "model"})
    print("Winner test R2:", round(grid.best_estimator_.score(X_test, y_test), 4), "\n")
    
elif chosen_model == 'sgd':

    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)                   # one column per digit
    print("Test accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Test macro-F1 :", round(f1_score(y_test, y_pred, average="macro"), 4))
    print("Test ROC AUC  :", round(roc_auc_score(y_test, proba, multi_class="ovr",
                                                  labels=pipe.classes_), 4))
     
    # A 10x10 confusion matrix is hard to read; list the biggest mix-ups instead.
    cm = confusion_matrix(y_test, y_pred, labels=pipe.classes_)
    off = [(cm[i, j], pipe.classes_[i], pipe.classes_[j])
           for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    off.sort(reverse=True)
    print("Most common mistakes (true -> predicted):",
          ", ".join(f"{t}->{p} x{n}" for n, t, p in off[:4]) or "none", "\n")
     
    # ------------------------------------------- 6. The loss decides the model
    # Same pipeline, different loss. Note which ones can give probabilities.
    print(f"{'loss':<26}{'CV accuracy':>12}   predict_proba?")
    for loss in ["log_loss", "modified_huber", "hinge", "squared_hinge", "perceptron"]:
        m = make(SGDClassifier(loss=loss, alpha=1e-4, random_state=42))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # a few losses need >1000 passes to settle
            s = cross_val_score(m, X, y, cv=cv_folds, scoring="accuracy")
        has = hasattr(m.named_steps["model"], "predict_proba")
        print(f"{loss:<26}{s.mean():>12.4f}   {'yes' if has else 'NO (use decision_function)'}")
    exact = cross_val_score(make(LogisticRegression(max_iter=5000)), X, y, cv=cv_folds, scoring="accuracy")
    print(f"{'LogisticRegression (exact)':<26}{exact.mean():>12.4f}   yes  <- what log_loss SGD approximates\n")
     
    # ------------------------------------------- 7. Scaling: why the scaler is mandatory
    # SGD takes steps whose size depends on the feature values. If a few columns are
    # in much bigger units, they dominate every step and the model barely learns.
    # We simulate that by putting 8 pixel columns in other units (x100), then compare.
    X_units = X.copy()
    X_units.iloc[:, :8] = X_units.iloc[:, :8] * 100
    for label, model in [("WITH scaler   ", make(SGDClassifier(loss="log_loss", random_state=42))),
                         ("WITHOUT scaler", Pipeline([("model", SGDClassifier(loss="log_loss", random_state=42))]))]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = cross_val_score(model, X_units, y, cv=cv_folds, scoring="accuracy")
        print(f"8 columns in other units, {label}: CV accuracy {s.mean():.4f}")
    print()
     
    # ------------------------------------------- 8. Learning from a stream: partial_fit
    # fit() studies ALL the data (many passes). partial_fit() does ONE pass over the batch
    # you give it and keeps what it learned, so you can feed data as it arrives.
    # Two rules: pass classes= on the FIRST call (the model cannot see future classes),
    # and scale with a scaler you fitted beforehand.
    prep = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())]).fit(X_train)
    Xs_train, Xs_test = prep.transform(X_train), prep.transform(X_test)
     
    stream = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=42)
    order = np.random.RandomState(0).permutation(len(Xs_train))
    batch = 100
    print(f"{'samples seen':>13}{'test accuracy':>15}{'t_ (updates)':>14}")
    for b, start in enumerate(range(0, len(order), batch), start=1):
        idx = order[start:start + batch]
        stream.partial_fit(Xs_train[idx], y_train.to_numpy()[idx], classes=np.unique(y))
        if b % 3 == 0 or start + batch >= len(order):
            seen = min(start + batch, len(order))
            print(f"{seen:>13}{stream.score(Xs_test, y_test):>15.4f}{stream.t_:>14,.0f}")
    print(f"(one pass of streaming reaches {stream.score(Xs_test, y_test):.4f}; "
          f"the full fit() above reached {accuracy_score(y_test, y_pred):.4f})\n")
     
    # ------------------------------------------- 9. Tuning
    # alpha: regularization strength (bigger = simpler model). Search it on a log scale.
    # penalty: l2 shrinks weights, l1 zeroes some, elasticnet mixes them.
    # Only losses that give probabilities, so ROC AUC / predict_proba keep working.
    param_grid = {
        "model__loss": ["log_loss", "modified_huber"],
        "model__penalty": ["l2", "l1", "elasticnet"],
        "model__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
    }
    f1_name = "f1" if y_train.nunique() == 2 else "f1_macro"
    grid = GridSearchCV(pipe, param_grid, cv=cv_folds, scoring=f1_name, n_jobs=-1, error_score="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # tiny alpha + l1 needs many passes to settle
        grid.fit(X_train, y_train)
     
    res = pd.DataFrame(grid.cv_results_)[["param_model__loss", "param_model__penalty",
                                          "param_model__alpha", "mean_test_score", "std_test_score"]]
    res.columns = ["loss", "penalty", "alpha", f"CV {f1_name}", "std"]
    res["alpha"] = res["alpha"].map(lambda a: f"{a:.0e}")   # 1e-05, not a rounded 0.000
    print(f"Top 5 of {len(res)} combinations:")
    print(res.sort_values(f"CV {f1_name}", ascending=False).head(5).round(4).to_string(index=False))
    print("\nBest params:", grid.best_params_)
    best = grid.best_estimator_
    print("Tuned test accuracy:", round(best.score(X_test, y_test), 4), "\n")
     
elif chosen_model == 'ridge':
    # ---------------------------------------------------------------- 6. Evaluate
    def report(name, model, X_, y_):
        pred = model.predict(X_)
        rmse = np.sqrt(mean_squared_error(y_, pred))
        print(f"{name:<26} R2 {r2_score(y_, pred):7.4f} | RMSE {rmse:6.2f} | "
              f"MAE {mean_absolute_error(y_, pred):6.2f}")
     
    baseline = make(DummyRegressor(strategy="mean"), scale=False).fit(X_train, y_train)
    ols = make(LinearRegression()).fit(X_train, y_train)
    cv_folds = KFold(n_splits=5, shuffle=True, random_state=42)
    report("always-the-mean (test)", baseline, X_test, y_test)
    report("LinearRegression (test)", ols, X_test, y_test)
    report("Ridge alpha=1 (test)", pipe, X_test, y_test)
    report("Ridge alpha=1 (train)", pipe, X_train, y_train)
    print()
     
    # ------------------------------------------- 7. Tune alpha
    # alpha is the one hyperparameter that matters. Search it on a LOG scale because
    # its effect is multiplicative (0.01 vs 0.02 is a tiny change, 10 vs 1000 is huge).
    alphas = np.logspace(-3, 3, 25)
    grid = GridSearchCV(pipe, {"model__alpha": alphas}, cv=cv_folds, scoring="r2",
                        n_jobs=-1, error_score="raise")
    grid.fit(X_train, y_train)
     
    curve = pd.Series(grid.cv_results_["mean_test_score"], index=alphas)
    print("CV R2 along the alpha path (every 3rd value):")
    print(curve.iloc[::3].round(4).rename_axis("alpha").to_string())
    alpha_best = grid.best_params_["model__alpha"]
    print(f"\nBest alpha (highest CV R2) = {alpha_best:.3g} | CV R2 = {grid.best_score_:.4f}")
     
    # The curve above is FLAT over a wide range, and the differences along it are far
    # smaller than the noise of cross-validation, so "the single best alpha" is partly luck.
    # The standard remedy is the one-standard-error rule: among all alphas whose score is
    # within one standard error of the best, take the LARGEST (the simplest, most shrunk model).
    res = pd.DataFrame(grid.cv_results_)
    i_best = res["mean_test_score"].idxmax()
    std_err = res.loc[i_best, "std_test_score"] / np.sqrt(cv_folds.get_n_splits())
    within = res[res["mean_test_score"] >= res.loc[i_best, "mean_test_score"] - std_err]
    alpha_1se = alphas[within.index.max()]
    print(f"One-standard-error rule: standard error = {std_err:.4f} -> largest alpha within it = {alpha_1se:.3g}")
     
    # A shortcut: RidgeCV finds alpha with an efficient leave-one-out trick, no grid needed.
    shortcut = make(RidgeCV(alphas=alphas)).fit(X_train, y_train)
    print(f"RidgeCV shortcut picks alpha = {shortcut.named_steps['model'].alpha_:.3g} "
          "(a different CV scheme, so it need not match exactly)")
    best = grid.best_estimator_
    report("Ridge tuned (test)", best, X_test, y_test)
    print()
     
    # ------------------------------------------- 8. Is Ridge really better than plain OLS?
    # Same folds for both models, many repeats: compare them fold by fold, not by one lucky split.
    rkf = RepeatedKFold(n_splits=5, n_repeats=20, random_state=0)
    r_ols = cross_val_score(make(LinearRegression()), X, y, cv=rkf, scoring="r2")
    r_rdg = cross_val_score(make(Ridge(alpha=alpha_best)), X, y, cv=rkf, scoring="r2")
    diff = r_rdg - r_ols
    print(f"Ridge(alpha={alpha_best:.3g}) - OLS over {len(diff)} paired folds: mean R2 difference "
          f"{diff.mean():+.4f} (std {diff.std():.4f}) | Ridge wins {np.mean(diff > 0):.0%} of folds")
    print("-> a gain this small is not a reason to choose Ridge for accuracy alone.\n")
     
    # ------------------------------------------- 9. The real benefit: stable coefficients
    # Refit on 300 bootstrap resamples. If the data barely changed but a coefficient swings
    # wildly, that coefficient cannot be trusted. Correlated features (s1 & s2, r=0.9) do
    # exactly that under OLS. Stability depends on alpha, and the alpha that is best for
    # accuracy is NOT automatically the one that is best for stability, so we show the trade-off.
    def bootstrap_coef_std(make_model, n=300, seed=0):
        rng = np.random.RandomState(seed)
        coefs = []
        for _ in range(n):
            idx = rng.randint(0, len(X), len(X))
            coefs.append(make_model().fit(X.iloc[idx], y.iloc[idx]).named_steps["model"].coef_)
        return np.std(coefs, axis=0), np.mean(coefs, axis=0)
     
    candidates = {
        "OLS (alpha=0)":                 lambda: make(LinearRegression()),
        f"Ridge alpha={alpha_best:.3g} (best CV)": lambda: make(Ridge(alpha=alpha_best)),
        f"Ridge alpha={alpha_1se:.3g} (1-SE rule)": lambda: make(Ridge(alpha=alpha_1se)),
    }
    cols = list(X.columns)
    rows, means = {}, {}
    for name, factory in candidates.items():
        sd, mu = bootstrap_coef_std(factory)
        rows[name] = {"CV R2": cross_val_score(factory(), X, y, cv=rkf, scoring="r2").mean(),
                      "std of s1": sd[cols.index("s1")], "std of s2": sd[cols.index("s2")],
                      "mean std (10 coefs)": sd.mean()}
        means[name] = mu
    print("Accuracy vs stability (std = how much a coefficient moves between resamples; smaller = steadier):")
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("\nAverage s1 / s2 coefficient (large and opposite under OLS = they were fighting each other):")
    print(pd.DataFrame(means, index=cols).T[["s1", "s2"]].round(1).to_string(), "\n")

elif chosen_model == "sgd_regressor":
    def report(name, model):
        pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        print(f"{name:<28} R2 {r2_score(y_test, pred):7.4f} | RMSE ${rmse:7,.0f} | "
              f"MAE ${mean_absolute_error(y_test, pred):6,.0f}")
              
    def summary(label, pr):
        """one line: overall quality + how the error looks at both ends of the price range"""
        rel = {g: 100 * np.mean(np.abs(y_test[groups == g] - pr[groups == g])) / y_test[groups == g].mean()
               for g in ("cheapest 20%", "priciest 20%")}
        print(f"{label:<28} R2 {r2_score(y_test, pr):.4f} | MAE ${mean_absolute_error(y_test, pr):5,.0f} | "
              f"below $0: {int((pr < 0).sum()):4d} | error as % of price: cheapest {rel['cheapest 20%']:.0f}%, "
              f"priciest {rel['priciest 20%']:.0f}%")
     
     
    baseline = make(DummyRegressor(strategy="mean")).fit(X_train, y_train)
    exact = make(LinearRegression()).fit(X_train, y_train)
    report("always-the-mean", baseline)
    report("LinearRegression (exact)", exact)
    report("SGDRegressor (test)", pipe)
    print("-> the same answer: SGD found what the exact formula finds.\n")
    
    # ------------------------------------------- 5. The loss, and the units of epsilon
    # huber and epsilon_insensitive have a threshold `epsilon` that is measured in the units
    # of the TARGET. Prices are in dollars, so scikit-learn's default epsilon=0.1 means
    # "treat errors above 10 cents as large", which is every error. Watch what happens.
    def try_model(label, model, fit_X=X_train, fit_y=y_train):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.fit(fit_X, fit_y)
        pred = model.predict(X_test)
        bad = sum("converge" in str(x.message) for x in w)
        print(f"{label:<52} R2 {r2_score(y_test, pred):8.4f} | MAE ${mean_absolute_error(y_test, pred):6,.0f}"
              f" | {'did NOT converge' if bad else 'converged'}")
     
    print("Loss and epsilon, target in DOLLARS:")
    try_model("huber, epsilon=0.1 (the default: ten cents)", make(SGDRegressor(loss="huber", random_state=42)))
    try_model("huber, epsilon=1000 (a thousand dollars)", make(SGDRegressor(loss="huber", epsilon=1000, random_state=42)))
    try_model("epsilon_insensitive, epsilon=100", make(SGDRegressor(loss="epsilon_insensitive", epsilon=100, random_state=42)))
     
    # The other fix: rescale the target, so that "0.1" means a tenth of a standard deviation.
    # TransformedTargetRegressor does that and converts predictions back to dollars.
    # NOTE: your memory system cannot store this wrapper (see the end of the answer), so for
    # huber prefer the epsilon-in-dollars fix above.
    scaled = lambda loss, eps: TransformedTargetRegressor(
        regressor=make(SGDRegressor(loss=loss, epsilon=eps, random_state=42)), transformer=StandardScaler())
    try_model("huber, epsilon=0.1 on a SCALED target", scaled("huber", 0.1))
    try_model("epsilon_insensitive, eps=0.1, SCALED target", scaled("epsilon_insensitive", 0.1))
    print("-> squared_error never cared (section 4); the robust losses care a lot.\n")
     
    # ------------------------------------------- 6. Learning from a stream: partial_fit
    # One pass over each batch, keeping what was learned. No classes= needed for a regressor.
    prep = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())]).fit(X_train)
    Xs_train, Xs_test = prep.transform(X_train), prep.transform(X_test)
    stream = SGDRegressor(loss="squared_error", random_state=42)
    batch = 4000
    print(f"{'samples seen':>13}{'test R2':>10}{'t_ (updates)':>14}")
    n_batches = int(np.ceil(len(Xs_train) / batch))
    for b, start in enumerate(range(0, len(Xs_train), batch), start=1):
        stream.partial_fit(Xs_train[start:start + batch], y_train.to_numpy()[start:start + batch])
        if b in (1, 2, 4, 8) or b == n_batches:
            print(f"{min(start + batch, len(Xs_train)):>13}{stream.score(Xs_test, y_test):>10.4f}{stream.t_:>14,.0f}")
    print(f"(exact LinearRegression: {exact.score(X_test, y_test):.4f})\n")
     
    # ------------------------------------------- 7. Learning-rate schedule and averaging
    # eta0 is the starting step size. Too small = slow. Too big = the weights EXPLODE, and with a
    # target in the thousands the gradients are large, so "too big" arrives early: a step size that
    # is harmless for a target between 0 and 1 can destroy the model here. average=True returns the
    # average of the weights over time instead of the last ones, which removes most of the jitter.
    print(f"{'setting':<40}{'CV R2':>8}{'std':>8}")
    for label, kw in [("invscaling, eta0=0.01 (default)", dict()),
                      ("constant, eta0=0.001", dict(learning_rate="constant", eta0=0.001)),
                      ("constant, eta0=0.05", dict(learning_rate="constant", eta0=0.05)),
                      ("adaptive, eta0=0.01", dict(learning_rate="adaptive", eta0=0.01)),
                      ("default + average=True", dict(average=True))]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = cross_val_score(make(SGDRegressor(random_state=42, **kw)), X, y, cv=cv_folds, scoring="r2")
        shown = (f"{s.mean():>8.4f}{s.std():>8.4f}" if s.mean() > -1
                 else f"{'DIVERGED':>8}   (R2 = {s.mean():.0e})")
        print(f"{label:<40}{shown}")
    print()
     
    # ------------------------------------------- 8. Tuning
    # squared_error has no epsilon to tune; huber does, and in DOLLARS. A list of dicts lets
    # each loss search only the settings that apply to it.
    penalties, alphas = ["l2", "l1", "elasticnet"], [1e-6, 1e-5, 1e-4, 1e-3]
    param_grid = [
        {"model__loss": ["squared_error"], "model__penalty": penalties, "model__alpha": alphas},
        {"model__loss": ["huber"], "model__epsilon": [100.0, 1000.0],
         "model__penalty": penalties, "model__alpha": alphas},
    ]
    grid = GridSearchCV(pipe, param_grid, cv=cv_folds, scoring="r2", n_jobs=-1, error_score="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")       # tiny alpha + l1 needs many passes to settle
        grid.fit(X_train, y_train)
     
    res = pd.DataFrame(grid.cv_results_)
    res["alpha"] = res["param_model__alpha"].map(lambda a: f"{a:.0e}")
    res["epsilon"] = res["param_model__epsilon"].map(lambda e: "-" if pd.isna(e) else f"{e:g}")
    top = res.sort_values("mean_test_score", ascending=False).head(5)
    print(f"Top 5 of {len(res)} combinations (R2, 5-fold):")
    print(top[["param_model__loss", "param_model__penalty", "alpha", "epsilon", "mean_test_score"]]
          .rename(columns={"param_model__loss": "loss", "param_model__penalty": "penalty",
                           "mean_test_score": "CV R2"}).round(4).to_string(index=False))
    best_by_loss = res.groupby("param_model__loss")["mean_test_score"].max()
    print("\nBest CV R2 per loss:", {k: round(v, 4) for k, v in best_by_loss.items()})
    print("-> huber has nothing to fix here: only 2 bad rows among 53,940. Robust losses pay off when\n"
          "   a real share of the targets is corrupted, not for a couple of typos.")
    best = grid.best_estimator_
    print("\nBest params:", grid.best_params_)
    print(f"Tuned test R2: {best.score(X_test, y_test):.4f}\n")
    
    # ------------------------------------------- 9. Where a straight line fails
    # R2 = 0.86 is a single number for ALL diamonds. Break the error down by price group.
    pred = best.predict(X_test)
    print(f"Predictions below $0: {int((pred < 0).sum())} of {len(pred):,}  (a line has no floor; a price does)")
    groups = pd.qcut(y_test, 5, labels=["cheapest 20%", "20-40%", "40-60%", "60-80%", "priciest 20%"])
    err = pd.DataFrame({"g": groups, "abs": np.abs(y_test - pred), "price": y_test})
    by = err.groupby("g", observed=True).agg(mean_price=("price", "mean"), MAE=("abs", "mean"))
    by["error as % of price"] = 100 * by["MAE"] / by["mean_price"]
    print(by.round(0).astype({"mean_price": int, "MAE": int}).to_string(), "\n")
    print("-> the same dollar error is a huge share of a cheap diamond's price. Price is multiplicative\n"
          "   (twice the carat is far more than twice the price): modelling log(price) and adding\n"
          "   cut/color/clarity are the real upgrades, not a different optimiser.\n")
          
    # ------------------------------------------- 10. The fix: model log(price)
    # Price is multiplicative (twice the carat is far more than twice the price). A straight line on
    # log(1 + price) turns that into something linear, and expm1 converts the answer back to dollars,
    # so a prediction can never be below zero. Same tuned model, only the target changes.
    log_model = make(TransformedTargetRegressor(regressor=clone(best.named_steps["model"]),
                                                func=np.log1p, inverse_func=np.expm1)).fit(X_train, y_train)
    summary("tuned, price in dollars", pred)
    summary("tuned, log(price)", log_model.predict(X_test))
    print("-> R2 in dollars drops a little (the model now minimises log error, not dollar error),\n"
          "   but the negatives disappear and the cheap diamonds stop being the worst-predicted ones.\n"
          "   Adding cut/color/clarity is the other real upgrade.\n")
    
             
elif chosen_model == 'logistic_regression':
    param_grid = [
    {
        "model__solver": ["lbfgs"],
        "model__l1_ratio": [0],
        "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"],
    },
    {
        "model__solver": ["saga"],
        "model__l1_ratio": [0.5, 1],
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"],
    },
    
    ]
    # Classes are mildly imbalanced (63/37), and "malignant" matters most, so we
    # optimise F1; swap in "accuracy" or "roc_auc" if you prefer.
    grid = GridSearchCV(pipe, param_grid, cv=5, scoring=f1_name, n_jobs=-1, error_score='raise')
    grid.fit(X_train, y_train)
 
    print("Best params:", grid.best_params_)
    print("Best CV F1 :", round(grid.best_score_, 4))
    best_model = grid.best_estimator_
    print("Tuned test accuracy:", round(best_model.score(X_test, y_test), 4), "\n")
else:
    pass
    
# save model:
if saved is None:
    assemble.save_model(conn, X, y, best_model if best_model is not None else pipe)
else:
    print('[>] Saved model loaded, saving model is not needed')


# ----------------------------------------------------------- 7. New predictions
best_model = best_model if best_model is not None else pipe


if sample == 'diabetes':
    new_patients = pd.DataFrame([
    {"Pregnancies": 2, "Glucose": 120, "BloodPressure": 70, "SkinThickness": 25,
     "Insulin": 80, "BMI": 28.5, "DiabetesPedigreeFunction": 0.35, "Age": 30},
    {"Pregnancies": 8, "Glucose": 183, "BloodPressure": 64, "SkinThickness": 0,
     "Insulin": 0, "BMI": 23.3, "DiabetesPedigreeFunction": 0.67, "Age": 54},
    ])
    # Treat impossible zeros as missing, same as in training
    new_patients[cols_with_hidden_nan] = new_patients[cols_with_hidden_nan].replace(0, np.nan)

    pred = best_model.predict(new_patients)
    proba = best_model.predict_proba(new_patients)[:, 1]
    for r in assemble.explain_predictions(best_model, new_patients, {0: "No diabetes", 1: "Diabetes"}, top_k=1):
        print(r["name"], r["confidence"])

    # Three hand-written wines (values taken from typical rows of each cultivar).
if sample == 'wine':
    new_wines = pd.DataFrame([
    [14.23, 1.71, 2.43, 15.6, 127, 2.80, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065],
    [12.37, 0.94, 1.36, 10.6,  88, 1.98, 0.57, 0.28, 0.42, 1.95, 1.05, 1.82,  520],
    [13.71, 5.65, 2.45, 20.5,  95, 1.68, 0.61, 0.52, 1.06, 7.70, 0.64, 1.74,  740],
    ], columns=X.columns)

    pred = best_model.predict(new_wines)
    proba = best_model.predict_proba(new_wines)      # one probability per class

    wine_names = dict(zip(range(3), class_names))
    for r in assemble.explain_predictions(best_model, new_wines, wine_names, top_k=2):
        print(r["name"], r["ranking"])

if sample == 'breast_cancer':
    class_means = X_train.groupby(y_train).mean()
    new_samples = pd.DataFrame([class_means.loc[0], class_means.loc[1]]).reset_index(drop=True)
    names = dict(zip(best_model.classes_, class_names))
    
    pred = best_model.predict(new_samples)
    proba = best_model.predict_proba(new_samples)
    
    for i, (p, pr) in enumerate(zip(pred, proba)):
        probs = ", ".join(f"{names[c]}={v:.3f}" for c, v in zip(best_model.classes_, pr))
        print(f"Sample {i + 1}: predicted {names[p]}  ({probs})")
        
if sample == 'california_housing' and task == 'regression':
    new_districts = pd.DataFrame([
    {"longitude": -122.23, "latitude": 37.88, "housing_median_age": 41, "total_rooms": 880,
     "total_bedrooms": 129, "population": 322, "households": 126, "median_income": 8.3},
    {"longitude": -118.30, "latitude": 34.05, "housing_median_age": 20, "total_rooms": 3000,
     "total_bedrooms": np.nan, "population": 2500, "households": 800, "median_income": 2.5},
     ])
     
    # predict() returns plain numbers. The missing total_bedrooms is filled by the
    # pipeline's imputer, exactly as in training.
    for i, p in enumerate(pipe.predict(new_districts), start=1):
        print(f"District {i}: predicted median house value = ${p:,.0f}")
        
if sample == 'pixels':
    best = best if best is not None else pipe
    names = {c: f"digit {c}" for c in best.classes_}
    samples = X_test.iloc[:3]
    pred = best.predict(samples)
    proba = best.predict_proba(samples)
    for i, (p, pr) in enumerate(zip(pred, proba), start=1):
        top = np.argsort(pr)[::-1][:3]
        shown = ", ".join(f"{names[best.classes_[j]]}={pr[j]:.2f}" for j in top)
        print(f"Image {i}: predicted {names[p]}  (true: {y_test.iloc[i - 1]})  top 3: {shown}")
        
        
if sample == 'progression' and task == 'regression':
    best = best if best is not None else pipe
    new_patients = pd.DataFrame([
    {"age": 50, "sex": 2, "bmi": 28.0, "bp": 100, "s1": 200, "s2": 120, "s3": 50, "s4": 4.0, "s5": 5.0, "s6": 90},
    {"age": 30, "sex": 1, "bmi": 21.0, "bp": 80,  "s1": 170, "s2": 95,  "s3": 60, "s4": 3.0, "s5": 4.2, "s6": 80},
    ])
    # predict() returns a plain number per row: the predicted progression score.
    for i, p in enumerate(best.predict(new_patients), start=1):
        print(f"Patient {i}: predicted disease progression = {p:.1f}")
        

if sample == 'diamond_cost' and task == 'regression':
    best = best if best is not None else pipe
    new_diamonds = pd.DataFrame([
    {"carat": 0.5, "depth": 61.8, "table": 56.0, "x": 5.1, "y": 5.12, "z": 3.16},
    {"carat": 1.5, "depth": 62.4, "table": 58.0, "x": 7.3, "y": 7.35, "z": np.nan},   # z missing
    ])
    # predict() returns plain dollar amounts; the missing z is filled by the pipeline's imputer.
    for i, p in enumerate(best.predict(new_diamonds), start=1):
        print(f"Diamond {i}: predicted price = ${p:,.0f}")
         
    

# net is the SNNNetwork Class, and Encoder is PoissonEncoder, both are required for Prediction and must be passed in this function, consider saving the SNN net and the encoder using json for later use.
# Small Note:
# - This architecture is not guaranteed to work best for Classifying tabular datas, its good for time series event based activity classification.
# net is the SNNNetwork Class, and Encoder is PoissonEncoder, both are required for Prediction and must be passed in this function, consider saving the SNN net and the encoder using json for later use.
# Small Note:
# - This architecture is not guaranteed to work best for Classifying tabular datas, its good for time series event based activity classification.
