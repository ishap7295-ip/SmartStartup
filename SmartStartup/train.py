from Dataset.Preprocessing import DataPreprocessing
from Models.Logistic_models import LogisticModel
from Models.Knn_model import KnnModel
from Models.RandomForest_model import RandomForestModel
from Models.SVM_model import SVMModel
from Models.XGBoost_model import XGBoostModel

def main():
    print("Loadind and Preprocessing Dataset")
    X_train, X_test, y_train, y_test = DataPreprocessing.load_and_preprocess()
    # print("X_train:",X_train.shape)
    # print("X_test:",X_test.shape)
    # print("y_train:",y_train.shape)
    # print("y_test:",y_test.shape)
     
    print("\nTrainig Logistic Regression Dataset")
    Logistic_Model = LogisticModel.train_logistic(X_train, X_test, y_train, y_test)
    
    print("\nKnn Models Dataset")
    knn_model = KnnModel.train_Knn(X_train, X_test, y_train, y_test)
    # print("X_train:",X_train.shape)
    # print("X_test:",X_test.shape)
    # print("y_train:",y_train.shape)
    # print("y_test:",y_test.shape)
    
    print("\nRandom Forest Models")
    rf_model = RandomForestModel.train_rf(X_train, X_test, y_train, y_test)
    
    print("\nSVM Models")
    svm_model = SVMModel.train_svm(X_train, X_test, y_train, y_test)
    
    print("\nXGBoost Models")
    xgboost_model = XGBoostModel.train_xgboost(X_train, X_test, y_train, y_test)

if __name__=="__main__":
    main()