"""Funktioner och klassen HealthAnalyzer för hälsostudien (Del 2).

Här ligger koden från Del 1 som flyttats till funktioner, och en klass som
samlar statistik, grafer och en enkel linjär regression.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Funktioner (flyttade från Del 1)
# ----------------------------------------------------------------------

def las_data(sokvag="data/health_study_dataset.csv"):
    """Läser in CSV-filen och returnerar en DataFrame.

    Parametrar:
        sokvag: relativ sökväg till filen.
    """
    return pd.read_csv(sokvag)


def konfidensintervall_normal(data, z=1.96):
    """Räknar ut ett 95 % konfidensintervall för medelvärdet.

    Formeln är medelvärde +/- z * standardfel, där standardfelet är
    standardavvikelsen delat med roten ur antalet observationer.

    Returnerar (nedre gräns, övre gräns).
    """
    data = np.asarray(data)
    medel = data.mean()
    standardfel = data.std(ddof=1) / np.sqrt(len(data))
    return medel - z * standardfel, medel + z * standardfel


def konfidensintervall_bootstrap(data, antal=10000):
    """Räknar ut ett 95 % konfidensintervall för medelvärdet med bootstrap.

    Drar `antal` nya stickprov med återläggning, räknar medelvärdet för varje
    och returnerar den 2,5:e och 97,5:e percentilen.
    """
    data = np.asarray(data)
    medelvarden = []
    for i in range(antal):
        urval = np.random.choice(data, size=len(data), replace=True)
        medelvarden.append(urval.mean())
    nedre, ovre = np.percentile(medelvarden, [2.5, 97.5])
    return nedre, ovre


# ----------------------------------------------------------------------
# Klassen
# ----------------------------------------------------------------------

class HealthAnalyzer:
    """Samlar statistik, grafer och en enkel regression för hälsostudien.

    Exempel:
        df = las_data()
        analys = HealthAnalyzer(df)
        analys.beskriv()
    """

    def __init__(self, df):
        """Sparar datan i objektet så att alla metoder kan använda den.

        Parametrar:
            df: DataFrame med hälsostudiens data.
        """
        self.df = df

    def beskriv(self):
        """Returnerar medel, median, min och max för de numeriska kolumnerna."""
        kolumner = ["age", "weight", "height", "systolic_bp", "cholesterol"]
        return self.df[kolumner].agg(["mean", "median", "min", "max"]).round(2)

    def rita_histogram(self, kolumn):
        """Ritar ett histogram över en kolumn.

        Parametrar:
            kolumn: namnet på kolumnen, t.ex. "systolic_bp".
        """
        plt.figure(figsize=(7, 4))
        plt.hist(self.df[kolumn], bins=20, edgecolor="black")
        plt.title("Fördelning av " + kolumn)
        plt.xlabel(kolumn)
        plt.ylabel("Antal personer")
        plt.show()

    def sjukdom_per_grupp(self, kolumn):
        """Räknar antal personer, antal sjuka och andel sjuka per grupp.

        Parametrar:
            kolumn: kolumnen att dela upp på, t.ex. "sex" eller "smoker".
        """
        tabell = self.df.groupby(kolumn)["disease"].agg(["count", "sum", "mean"])
        tabell.columns = ["antal", "sjuka", "andel_sjuka"]
        tabell["andel_sjuka"] = (tabell["andel_sjuka"] * 100).round(1)
        return tabell

    def rita_sjukdom_per_grupp(self, kolumn):
        """Ritar ett stapeldiagram över andelen sjuka per grupp.

        Parametrar:
            kolumn: kolumnen att dela upp på, t.ex. "sex".
        """
        tabell = self.sjukdom_per_grupp(kolumn)
        plt.figure(figsize=(5, 4))
        plt.bar(tabell.index.astype(str), tabell["andel_sjuka"])
        plt.title("Andel med sjukdomen per " + kolumn)
        plt.ylabel("Andel sjuka (%)")
        plt.show()

    def enkel_regression(self, x_kol, y_kol="systolic_bp"):
        """Enkel linjär regression med matriser.

        Bygger en matris X (en kolumn med ettor och en med x-värdena) och en
        vektor y, och räknar ut beta med normalekvationen:
            beta = (X^T X)^-1 X^T y

        Parametrar:
            x_kol: kolumnen som förklarar, t.ex. "age".
            y_kol: kolumnen som ska förutsägas.

        Returnerar (skärningspunkt, lutning, R²).
        """
        X = np.column_stack([np.ones(len(self.df)), self.df[x_kol].values])
        y = self.df[y_kol].values

        beta = np.linalg.inv(X.T @ X) @ X.T @ y

        forutsagt = X @ beta
        fel = ((y - forutsagt) ** 2).sum()
        total = ((y - y.mean()) ** 2).sum()
        r2 = 1 - fel / total

        return beta[0], beta[1], r2

    def rita_regression(self, x_kol, y_kol="systolic_bp"):
        """Ritar ett spridningsdiagram med regressionslinjen.

        Parametrar:
            x_kol: kolumnen på x-axeln, t.ex. "age".
            y_kol: kolumnen på y-axeln.
        """
        skarning, lutning, r2 = self.enkel_regression(x_kol, y_kol)
        x = self.df[x_kol].values
        y = self.df[y_kol].values

        plt.figure(figsize=(7, 4))
        plt.scatter(x, y, alpha=0.4)
        linje_x = np.array([x.min(), x.max()])
        plt.plot(linje_x, skarning + lutning * linje_x, color="red",
                 label="Regressionslinje (R² = " + str(round(r2, 2)) + ")")
        plt.title(y_kol + " mot " + x_kol)
        plt.xlabel(x_kol)
        plt.ylabel(y_kol)
        plt.legend()
        plt.show()
