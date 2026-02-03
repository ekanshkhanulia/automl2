import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr


class SurrogateModel:

    def __init__(self, config_space):
        self.config_space = config_space
        self.df = None
        self.model = None
        
        # metrics stored for the report
        self.spearman = None
        self.mse = None
        self.r2 = None

    def fit(self, df):
        """
        Fits the surrogate model AND evaluates it using:
        - Spearman correlation
        - MSE
        - R²

        This matches the assignment requirement:
        'demonstrate surrogate model using a holdout set and reporting Spearman correlation'.
        """

        self.df = df.copy()

      
        X = df.iloc[:, :-1]     # hyperparameters + anchor_size
        y = df.iloc[:, -1]      # score

        categorical_cols = X.select_dtypes(include=['object', 'category']).columns
        numeric_cols = X.select_dtypes(exclude=['object', 'category']).columns

        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
                ('num', 'passthrough', numeric_cols)
            ]
        )

        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(random_state=42))
        ])

        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        # compute metrics
        self.mse = mean_squared_error(y_test, y_pred)
        self.r2 = r2_score(y_test, y_pred)
        self.spearman = spearmanr(y_test, y_pred).correlation

        print(" Surrogate model evaluation ")
        print(f"Spearman correlation: {self.spearman:.4f}")
        print(f"MSE: {self.mse:.6f}")
        print(f"R²: {self.r2:.4f}")
        

       
        pipeline.fit(X, y)
        self.model = pipeline

    def predict(self, theta_new):

        # fill missing hyperparameters
        complete_theta = {}
        
        
        fallback = self.df.iloc[0]

        for hp in self.df.columns[:-1]:   # all hyperparams + anchor_size
            if hp in theta_new:
                complete_theta[hp] = theta_new[hp]
            elif hp == "anchor_size":
                
                continue
            else:
                complete_theta[hp] = fallback[hp]

        # anchor_size must be provided
        complete_theta["anchor_size"] = theta_new["anchor_size"]

        X_new = pd.DataFrame([complete_theta])
        return float(self.model.predict(X_new)[0])