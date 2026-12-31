from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle 
import json ## Javascript object Notation

class LogisticModel:
    def train_logistic(X_train, X_test, y_train, y_test ):
        # print("X_train:",X_train.shape)
        # print("X_test:",X_test.shape)
        # print("y_train:",y_train.shape)
        # print("y_test:",y_test.shape)
    
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train,y_train)
        # y_pred = model.predict(X_test)
        # accuracy = accuracy_score(y_test,y_pred)
        # print("\nLogistic nRegression Accuracy:",accuracy)
        
        
        ##Prediction
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
                
        ##Accuracy score
        train_acc = accuracy_score(y_train,y_train_pred)
        test_acc = accuracy_score(y_test,y_test_pred)
                
        print("Logistic Model Train Accuracy :",train_acc)
        print("Logistic Model Test Accuracy :",test_acc)
          
        ##save metrics
        metrics = {
            "train_accuracy" : train_acc,
            "test_accuracy" : test_acc
        }      
        
        with open("Models/Logistic_model.json","w") as f:
            json.dump(metrics,f)
        
        ##save model
        pickle.dump(model, open("Models/Logistic_model.pkl","wb")) ##wb=to write in binary and this line save the model 
        return model