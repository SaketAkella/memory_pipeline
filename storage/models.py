"""
storage/models.py — SQLAlchemy ORM models
"""
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float,
    DateTime, ForeignKey, Text, Boolean
)
from sqlalchemy.orm import DeclarativeBase, relationship, Session
from config import DB_PATH


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"

    id          = Column(Integer, primary_key=True)
    doi         = Column(String, unique=True, nullable=True)
    title       = Column(Text,   nullable=False)
    authors     = Column(Text)                      # comma-separated
    year        = Column(Integer)
    journal     = Column(String)
    abstract    = Column(Text)
    pdf_path    = Column(String)                    # local path
    source_url  = Column(String)
    downloaded  = Column(Boolean, default=False)
    parsed      = Column(Boolean, default=False)
    extracted   = Column(Boolean, default=False)
    created_at  = Column(DateTime, default=datetime.utcnow)

    devices     = relationship("Device",    back_populates="paper", cascade="all, delete")


class Device(Base):
    __tablename__ = "devices"

    id           = Column(Integer, primary_key=True)
    paper_id     = Column(Integer, ForeignKey("papers.id"), nullable=False)
    device_type  = Column(String)    # RRAM, PCM, Flash, MRAM, FeFET, …
    material     = Column(String)    # e.g. HfO2, GST, NVM
    structure    = Column(String)    # e.g. 1T1R, MIM, MIS
    notes        = Column(Text)

    paper        = relationship("Paper",     back_populates="devices")
    parameters   = relationship("Parameter", back_populates="device", cascade="all, delete")


class Parameter(Base):
    __tablename__ = "parameters"

    id           = Column(Integer, primary_key=True)
    device_id    = Column(Integer, ForeignKey("devices.id"), nullable=False)
    name         = Column(String,  nullable=False)   # canonical name from config
    raw_name     = Column(String)                    # as it appeared in the paper
    value        = Column(Float)
    value_str    = Column(String)                    # original string (e.g. "~10^6")
    unit         = Column(String)
    condition    = Column(String)                    # e.g. "at 85°C", "after 10^6 cycles"
    confidence   = Column(Float)                     # 0-1 from LLM
    source       = Column(String)                    # "table", "abstract", "body"
    created_at   = Column(DateTime, default=datetime.utcnow)

    device       = relationship("Device", back_populates="parameters")


# ── Engine helpers ─────────────────────────────────────────────────────────────

def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}", echo=False)


def init_db():
    engine = get_engine()
    Base.metadata.create_all(engine)
    return engine


def get_session() -> Session:
    engine = get_engine()
    return Session(engine)
