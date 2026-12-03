from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.model_builder import model_builder
from src.model_predictor import model_predictor
from src.model_evaluator import model_evaluator
from src.logger import logger

def main():
    try:
        #Step1 : Data Ingestion 
        logger.info("starting Mlops Pipeline")
        df = data_ingestion()
        logger.info(f"Data ingestion Completed {df.shape}")
        
        # step2 : Data Preprocessing 
        logger.info("starting Data Preprocessing")
        X_train_resample,X_test_transform,y_train_resample,y_test = data_preprocessing(df)
        logger.info("Data preprocessing completed")
        
        #Step3 : Model Building 
        logger.info("starting model building")
        automl = model_builder( X_train_resample,y_train_resample)
        logger.info("model building completed")
        
        #Step4 : Model Prediction 
        logger.info("starting model Prediction")
        y_pred = model_predictor(X_test_transform)
        logger.info("model Prediction Completed ")
        
        #Step5 : Model Evaluation 
        logger.info("starting Model evaluation")
        accuracy,precision,recall,f1,report = model_evaluator(y_test,y_pred)
        logger.info("model Evaluation completed")
        
    except Exception as e:
        logger.exception('An error occurred as {e}') 
        raise
    
        
    
    
main()