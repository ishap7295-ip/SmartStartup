from sklearn.preprocessing import LabelEncoder

Labels = ["cat","monkey","bird","dog"]
le = LabelEncoder()


##convert words into numbers
encoded = le.fit_transform(Labels)
print(encoded)

##convert numbers into words
print(le.inverse_transform(encoded))