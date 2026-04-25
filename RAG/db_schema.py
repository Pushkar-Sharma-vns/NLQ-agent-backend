from datetime import datetime
from enum import Enum

from peewee import Model, SqliteDatabase, AutoField, DateTimeField, CharField, IntegerField

# Initialize the SQLite3 database
db = SqliteDatabase('nlq_rag.db')


class BaseModel(Model):
    class Meta:
        database = db


class Status(Enum):
    PROCESS_STARTED = 'PROCESS_STARTED'
    DATA_CREATION = 'DATA_CREATION'
    EMBEDDINGS_GENERATION = 'EMBEDDINGS_GENERATION'
    INGESTION = 'INGESTION'
    COMPLETED = 'COMPLETED'
    ERROR = 'ERROR'


class SchemaIngestion(BaseModel):
    id = AutoField()
    created_at = DateTimeField(default=datetime.now)
    updated_at = DateTimeField(default=datetime.now)
    db_identifier = CharField(max_length=100)
    db_name = CharField(max_length=255, default='')
    collection_count = IntegerField(null=True)
    status = CharField(choices=[(s.name, s.value) for s in Status])
    ingestion_time = IntegerField(null=True)

    def save(self, *args, **kwargs):
        self.updated_at = datetime.now()
        super().save(*args, **kwargs)


# Auto-create tables (disabled — DB tracking bypassed for testing)
# db.connect()
# db.create_tables([SchemaIngestion])
