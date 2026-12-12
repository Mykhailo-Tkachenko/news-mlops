"""Monthly news ETL: one DAG run is one calendar month, taken from the data interval."""

from __future__ import annotations

import pendulum
from airflow.sdk import Param, dag, get_current_context, task
from airflow.timetables.interval import CronDataIntervalTimetable

FAULTS = ["none", "unknown_category", "few_rows", "missing_column"]


def _start():
    """Start of the data interval of this run. Never the wall clock."""
    return get_current_context()["data_interval_start"]


@dag(
    dag_id="news_etl",
    schedule=CronDataIntervalTimetable("@monthly", timezone="UTC"),
    start_date=pendulum.datetime(2012, 2, 1, tz="UTC"),
    end_date=pendulum.datetime(2017, 12, 31, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    params={
        "fault": Param(
            "none",
            type="string",
            enum=FAULTS,
            description="Break the batch on purpose to prove that the gates fail.",
        )
    },
    tags=["lab2"],
)
def news_etl():
    @task
    def extract():
        from news_pipeline import extract as run

        return run(_start(), get_current_context()["params"]["fault"])

    @task
    def validate():
        from news_pipeline import validate as run

        return run(_start())

    @task
    def transform():
        from news_pipeline import transform as run

        return run(_start())

    @task
    def load():
        from news_pipeline import load as run

        return run(_start())

    @task
    def build_features():
        from news_pipeline import build_features as run

        return run(_start())

    @task
    def quality_check():
        from news_pipeline import quality_check as run

        return run(_start())

    extract() >> validate() >> transform() >> load() >> build_features() >> quality_check()


news_etl()
