"""Optional PostgreSQL feature lookup; no DB access for ordinary inference."""
import os
from contextlib import closing
from dataclasses import dataclass, field


class UnknownFeature(Exception):
    pass


class FeatureStoreUnavailable(Exception):
    pass


@dataclass(frozen=True)
class FeatureStore:
    host: str
    database: str
    username: str
    password: str = field(repr=False)
    port: int = 5432

    @classmethod
    def from_env(cls):
        host = os.getenv('DB_HOST')
        if not host:
            return None
        values = [os.getenv(k) for k in ('DB_NAME', 'DB_USER', 'DB_PASSWORD')]
        if not all(values):
            raise ValueError('Incomplete feature store configuration')
        port = int(os.getenv('DB_PORT', '5432'))
        if not 1 <= port <= 65535:
            raise ValueError('Invalid feature store port')
        return cls(host, *values, port=port)

    def lookup_medinc(self, feature_id):
        # Lazy import: the base OIP path never opens a DB connection.
        import psycopg2
        try:
            with closing(psycopg2.connect(
                host=self.host, port=self.port, dbname=self.database,
                user=self.username, password=self.password,
                connect_timeout=3,
                options='-c statement_timeout=3000 -c default_transaction_read_only=on',
            )) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        'SELECT medinc FROM housing_features WHERE feature_id = %s',
                        (feature_id,),
                    )
                    row = cursor.fetchone()
        except psycopg2.Error:
            # Do not expose credentials or server diagnostics to clients.
            raise FeatureStoreUnavailable() from None
        if row is None:
            raise UnknownFeature()
        return float(row[0])
