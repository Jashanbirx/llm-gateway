"""Docker may not be installed here, so check what can be checked without it."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent


async def test_grafana_queries_run_on_the_real_schema(app):
    for panel in json.loads((ROOT / "deploy/grafana/dashboards/gateway.json").read_text())["panels"]:
        sql = panel["targets"][0]["rawSql"]
        sql = sql.replace("$__timeFilter(ts)", "ts > now() - interval '1 hour'")
        sql = sql.replace("$__timeGroupAlias(ts, $__interval)", "date_trunc('minute', ts) AS time")
        await app.state.db.fetch(sql)


def test_yaml_parses():
    for path in [ROOT / "docker-compose.yml", *ROOT.glob("deploy/**/*.yml")]:
        assert yaml.safe_load(path.read_text())
