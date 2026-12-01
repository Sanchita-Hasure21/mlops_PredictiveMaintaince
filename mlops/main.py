from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.model_builder import model_build
from src.model_predictor import model_predict
from src.model_evaluator import model_evaluate
from src.logger import logger

def main():
    #Step1 : Data Ingestion 
    df = data_ingestion()
    
    # step2 : Data Preprocessing 
    X_train_resample,X_test_transform,y_train_resample,y_test = data_preprocessing(df)
    
    #Step3 : Model Building 
    automl = model_build( X_train_resample,X_test_transform,y_train_resample,y_test)
    
    #Step4 : Model Prediction 
    y_pred = model_predict(X_train_resample,X_test_transform, y_train_resample,y_test,automl)
    
    #Step5 : Model Evaluation 
    report,conf_matrix= model_evaluate(X_train_resample,X_test_transform, y_train_resample,y_test,automl,y_pred)
   
    
main()