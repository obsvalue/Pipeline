import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TITLE_MAP = {'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'}
TITLES = ['Mr', 'Miss', 'Mrs', 'Master', 'Rare']
DECKS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'T', 'U']
EMBARKED = ['C', 'Q', 'S']
AGE_BINS = [0, 13, 20, 45, 100]


def _title(name):
    t = name.str.extract(r' ([A-Za-z]+)\.', expand=False).replace(TITLE_MAP)
    return t.where(t.isin(['Mr', 'Miss', 'Mrs', 'Master']), 'Rare')


def _surname(name):
    return name.str.split(',').str[0].str.strip()


def _deck(cabin):
    d = cabin.str[0].str.upper().fillna('U')
    return d.where(d.isin(DECKS[:-1]), 'U')


def _ticket_prefix(ticket):
    p = ticket.str.replace(r'[^A-Za-z]', '', regex=True).str.upper()
    return p.replace('', 'NONE')


class TitanicPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, mode='linear', aux_df=None, use_group_survival=True):
        self.mode = mode
        self.aux_df = aux_df
        self.use_group_survival = use_group_survival

    def fit(self, X, y=None):
        df = X.copy()
        df['Surname'] = _surname(df['Name'])
        self.age_medians_ = df.groupby(['Pclass', 'Sex'])['Age'].median()
        self.global_age_median_ = df['Age'].median()
        self.fare_median_ = df['Fare'].median()
        self.embarked_mode_ = df['Embarked'].mode()[0]
        self.surv_prior_ = float(np.mean(y)) if y is not None else 0.38

        pool = df if self.aux_df is None else pd.concat([df, self.aux_df], ignore_index=True)
        pool = pool.copy()
        pool['Surname'] = _surname(pool['Name'])
        pool['Prefix'] = _ticket_prefix(pool['Ticket'])
        self.ticket_counts_ = pool['Ticket'].value_counts()
        self.surname_counts_ = pool['Surname'].value_counts()
        vc = pool['Prefix'].value_counts()
        self.prefixes_ = vc[vc >= 5].index.tolist() or ['NONE']

        self.ticket_surv_ = self.surname_surv_ = self.row_target_ = None
        if self.use_group_survival and y is not None:
            tmp = df[['PassengerId', 'Ticket', 'Surname']].copy()
            tmp['y'] = np.asarray(y, dtype=float)
            self.ticket_surv_ = tmp.groupby('Ticket')['y'].agg(['sum', 'count'])
            self.surname_surv_ = tmp.groupby('Surname')['y'].agg(['sum', 'count'])
            self.row_target_ = tmp.set_index('PassengerId')['y']

        self.feature_columns_ = None
        out = self.transform(df)
        self.feature_columns_ = out.columns.tolist()
        self._fit_transformed_ = out
        return self

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self._fit_transformed_.copy()

    def _surv_rate(self, df, key, stats):
        s = df[key].map(stats['sum']).fillna(0.0)
        c = df[key].map(stats['count']).fillna(0.0)
        own = df['PassengerId'].map(self.row_target_)
        s = s - own.fillna(0.0)
        c = c - own.notna().astype(float)
        k = 3.0
        return (s + k * self.surv_prior_) / (c + k)

    def transform(self, X):
        df = X.copy()

        df['Age_isna'] = df['Age'].isna().astype(int)
        df['Has_Cabin'] = df['Cabin'].notna().astype(int)
        df['Nans_count'] = df.isna().sum(axis=1)

        df['Surname'] = _surname(df['Name'])
        df['Title'] = _title(df['Name'])
        df['Deck'] = _deck(df['Cabin'])
        df['Prefix'] = _ticket_prefix(df['Ticket'])
        df['Prefix'] = df['Prefix'].where(df['Prefix'].isin(self.prefixes_), 'OTHER')

        gm = df.set_index(['Pclass', 'Sex']).index.map(self.age_medians_)
        df['Age'] = df['Age'].fillna(pd.Series(gm, index=df.index)).fillna(self.global_age_median_)
        df['Embarked'] = df['Embarked'].fillna(self.embarked_mode_)
        fare = df['Fare'].fillna(self.fare_median_)

        df['Ticket_Group_Size'] = df['Ticket'].map(self.ticket_counts_).fillna(1).astype(int)
        df['Surname_Group_Size'] = df['Surname'].map(self.surname_counts_).fillna(1).astype(int)

        df['Family_Size'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['Family_Size'] == 1).astype(int)
        df['Fare_Per_Person'] = fare / df['Ticket_Group_Size'].clip(lower=1)
        df['Age_Pclass'] = df['Age'] * df['Pclass']

        df['Family_Bin'] = pd.cut(df['Family_Size'], [0, 1, 4, 20], labels=[0, 1, 2]).astype(int)
        df['Age_Bin'] = pd.cut(df['Age'], AGE_BINS, labels=[0, 1, 2, 3]).astype(int)
        df['Child'] = ((df['Age'] < 14) | (df['Title'] == 'Master')).astype(int)
        df['Mother'] = ((df['Sex'] == 'female') & (df['Parch'] > 0)
                        & (df['Age'] > 18) & (df['Title'] == 'Mrs')).astype(int)
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
        if self.ticket_surv_ is not None:
            df['Ticket_Surv_Rate'] = self._surv_rate(df, 'Ticket', self.ticket_surv_)
            df['Surname_Surv_Rate'] = self._surv_rate(df, 'Surname', self.surname_surv_)

        df['Pclass_Sex'] = df['Pclass'].astype(str) + '_' + df['Sex'].astype(str)
        if self.mode == 'linear':
            df['Fare_Log'] = np.log1p(fare)
            df = pd.get_dummies(
                df, columns=['Embarked', 'Title', 'Deck', 'Prefix', 'Pclass_Sex'],
                drop_first=True, dtype=int,
            )
        else:
            df['Title'] = df['Title'].map({t: i for i, t in enumerate(TITLES)})
            df['Deck'] = df['Deck'].map({d: i for i, d in enumerate(DECKS)})
            df['Embarked'] = df['Embarked'].map({e: i for i, e in enumerate(EMBARKED)})
            df['Prefix'] = df['Prefix'].map({p: i for i, p in enumerate(self.prefixes_ + ['OTHER'])})
            df['Pclass_Sex'] = df['Pclass'] * 2 + df['Sex']
            df['Fare'] = fare
        drop = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'Surname']
        if self.mode == 'linear':
            drop.append('Fare')
        df = df.drop(columns=[c for c in drop if c in df.columns])
        if self.feature_columns_ is not None:
            df = df.reindex(columns=self.feature_columns_, fill_value=0)
        return df