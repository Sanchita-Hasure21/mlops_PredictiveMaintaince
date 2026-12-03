from src.logger import logger 
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,precision_score,f1_score,recall_score
from pathlib import Path

#define base path for the project 
path_lib = Path(__file__).parent.parent

#define paths for logs and models 
path_logs = path_lib / "logs"
path_models = path_lib / "models"

#ensure directories exist 
path_logs.mkdir(parents=True,exist_ok=True)
path_models.mkdir(parents=True,exist_ok=True)

def model_evaluator(y_test,y_pred):
    try:
        accuracy = accuracy_score(y_test,y_pred)
        precision = precision_score(y_test,y_pred)
        recall = recall_score(y_test,y_pred)
        f1 = f1_score(y_test,y_pred)
        report = classification_report(y_test,y_pred)
        
        logger.info(f"Model evaluation metrics: \n Accuracy:{accuracy}\n Precision: {precision}\n Recall: {recall}\n F1_score:{f1}\n Classification report:{report}")
        return{accuracy,precision,recall,f1,report}
        
    except Exception as e :
        logger.exception(f"An error occured during model evaluation {e}")
        raise 
    
        
     
   