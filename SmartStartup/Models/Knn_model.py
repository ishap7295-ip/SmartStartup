from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import pickle
import json

class KnnModel:
    def train_Knn(X_train, X_test, y_train, y_test ):
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_train,y_train)
        # prediction = model.predict(X_test)
        # accuracy = accuracy_score(y_test,prediction)
        # print("KNN accuracy:",accuracy)
        
        
        ##Prediction
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
                        
        ##Accuracy score
        train_acc = accuracy_score(y_train,y_train_pred)
        test_acc = accuracy_score(y_test,y_test_pred)
                        
        print("Knn Model Train Accuracy :",train_acc)
        print("Knn Model Test Accuracy :",test_acc)
                      
        ##save metrics
        metrics = {
            "train_accuracy" : train_acc,
            "test_accuracy" : test_acc
        }      
        
        with open("Models/knn_model.json","w") as f:
            json.dump(metrics,f)  
        ##save model
        pickle.dump(model, open("Models/knn_model.pkl","wb")) 
        return model