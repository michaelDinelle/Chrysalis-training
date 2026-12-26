"""Dashboard, README and results.tsv agreement. Only the live check reads the running server."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import urllib.request

import progress
import series
from delete_run import delete_run


KEYS = {"CORE", "MMLU bits per byte",
        "GSM8K bits per byte", "MATH bits per byte", "HumanEval bits per byte",
        "Validation bits per byte"}


class LiveDashboard(unittest.TestCase):
    def test_live(self):
        with urllib.request.urlopen("http://127.0.0.1:8686/api/state", timeout=10) as response:
            state = json.load(response)
        self.assertEqual(Path("progress.svg").read_text(),progress.chart(series.snapshot()))
        panels=ET.parse("progress.svg").findall(".//{*}g[@id]")
        self.assertEqual(len(panels),len(KEYS))
        self.assertEqual({key for key, *_ in progress.PANELS}, KEYS)
        rows = series.history()
        self.assertEqual(state.get("reference"), series.snapshot()["reference"])
        self.assertEqual(state["champion"], (series.champion() or {}).get("run"))
        self.assertEqual(state["history"], [
            dict(experiment=i, bpb=float(r["val_bpb"])) for i,r in enumerate(rows,1) if r["val_bpb"]])
        cards = {r["name"]: r for r in state["runs"]}
        for i,row in enumerate(rows,1):
            if not row["val_bpb"]:
                self.assertFalse(cards.get(row["run"], {}).get("evals"))
                continue
            point, = cards[row["run"]]["evals"]
            self.assertEqual(point["diagnostics"], "complete")
            self.assertEqual(point["step"], int(row["steps"]))
            self.assertEqual(point["tokens"], int(row["tokens"]))
            self.assertEqual(set(point["bench"]), KEYS)
            for panel, (key,*_) in zip(panels,progress.PANELS,strict=True):
                dot, = panel.findall(f'{{*}}circle[@data-experiment="{i}"]')
                self.assertEqual(float(dot.get("data-value")),point["bench"][key])
            self.assertEqual(point["bench"], {**series.diagnostics(row),
                                              "Validation bits per byte": float(row["val_bpb"])})

class History(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        shutil.copyfile('series.py',self.root/'series.py')

    def board(self):
        js="""import {Board} from './dashboard/src/runs.ts';
        console.log(JSON.stringify(new Board(process.env.FIXTURE+'/runs',.47,{samples:[],gpu:'fixture'}).state()))"""
        return json.loads(subprocess.check_output(['dashboard/bun','-e',js],env={**os.environ,'FIXTURE':str(self.root)}))

    def test_external_reference(self):
        # Make the reference artificially better than any trial. It can never win.
        rows = []
        for i in range(2):
            name = f"20260101T00000{i}Z-aaaaaa"
            rows.append(dict({k: "" for k in series.FIELDS}, run=name, status="keep", gpu="fixture",
                             parent=rows[0]["run"] if i else "", val_bpb=str(1.2 - i/10),
                             seconds="300.1", steps="200", tokens="52428800", diag_state="complete",
                             checkpoint=f"runs/{name}/final", **{k: "0.5" for k in series.COLUMNS}))
        ref = dict(rows[0], run="nanochat-d6", parent="", status="reference", source="compare.py", diag_s="60",
                   checkpoint="", val_bpb="0.01", diag_state="complete")
        series.write_rows(self.root, rows, reference=ref)
        before = series.snapshot(self.root)
        self.assertEqual(series.history(self.root), rows)
        self.assertEqual(before["attempts"], len(rows))
        self.assertEqual(before["champion"], series.winner(rows)["run"])
        self.assertEqual(self.board()["reference"], before["reference"])
        self.assertEqual(set(before["reference"]["bench"]), KEYS)
        tree = ET.parse(self.root / "progress.svg")
        for i, (key, *_) in enumerate(progress.PANELS):
            panel = tree.find(f".//{{*}}g[@id='metric-{i}']")
            line, = panel.findall("{*}line[@data-reference]")
            self.assertEqual(line.get("y1"), line.get("y2"))
            self.assertEqual(line.get("stroke-dasharray"), "0 6")
            self.assertEqual(float(line.get("data-value")), before["reference"]["bench"][key])
            self.assertEqual(len(panel.findall("{*}circle")), len(rows))
        for bad in (dict(core=""), dict(parent=rows[0]["run"]), dict(val_bpb="nan"), dict(steps="1.5")):
            with self.assertRaises(ValueError):
                series.write_rows(self.root, rows, reference={**ref, **bad})
        self.assertEqual(series.snapshot(self.root), before)
        for change in (dict(gpu="other"), dict(seconds=600)):
            series.write_rows(self.root,rows,reference={**ref, **change})
            self.assertNotIn("data-reference=", (self.root / "progress.svg").read_text())
        series.write_rows(self.root, rows, reference=ref)
        delete_run(self.root, rows[0]["run"], series.snapshot(self.root)["rows"][0]["recordKey"])
        self.assertIn("nanochat-d6", (self.root / "results.tsv").read_text())
        self.assertNotIn(rows[0]["run"], (self.root / "results.tsv").read_text())
        self.assertEqual(series.snapshot(self.root)["attempts"], len(rows)-1)

    def test_comparison_never_starts_unattended(self):
        for args in ([], ["--once"], ["--rescore"]):
            p = subprocess.run([sys.executable, "-B", "compare.py", *args], input="RUN ONCE\n",
                               capture_output=True, text=True, timeout=5)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("Manual comparison only", p.stderr)

    def test_missing_folder_and_stale_traces(self):
        shutil.copyfile('results.tsv',self.root/'results.tsv')
        progress.render(self.root)
        view=series.snapshot(self.root)
        self.assertEqual(series.checkpoints(self.root),{})
        board=self.board()
        self.assertEqual(board['champion'],view['champion'])
        self.assertEqual(board['history'],view['history'])
        cards={r['name']:r for r in board['runs']}
        self.assertEqual(set(cards),{r['run'] for r in view['rows']})
        for row in view['rows']:
            card=cards[row['run']]
            self.assertEqual((card['step'],card['tokens'],card['status']),(row['steps'],row['tokens'],row['state']))
            if row['bench']:
                self.assertEqual(card['evals'][0]['bench'],row['bench'])
        live='20991231T235959Z-ffffff'
        stale=self.root/'runs'/live
        stale.mkdir(parents=True)
        (stale/'log.jsonl').write_text('{"event":"start","step":0}\n')
        (self.root/'logs').mkdir()
        with (self.root/'logs/trial.lock').open('w') as f:
            f.write(live)
            f.flush()
            fcntl.lockf(f,fcntl.LOCK_EX)
            self.assertIn(live,[r['name'] for r in self.board()['runs']])
        self.assertNotIn(live,[r['name'] for r in self.board()['runs']])
        for name in cards:
            card = next(r for r in self.board()["runs"] if r["name"] == name)
            with self.assertRaises(ValueError):
                delete_run(self.root,name,"record-0")
            delete_run(self.root,name,card["deletionKey"])
            self.assertNotIn(name,[r['name'] for r in self.board()['runs']])
            self.assertEqual((self.root/'progress.svg').read_text(),progress.chart(series.snapshot(self.root)))
        self.assertEqual(self.board()['runs'],[])

    def test_live_timed_schedule(self):
        name = '20991231T235959Z-abcdef'
        out = self.root/'runs'/name
        out.mkdir(parents=True)
        (self.root/'logs').mkdir()
        with (self.root/'logs/trial.lock').open('w') as lock:
            lock.write(name)
            lock.flush()
            fcntl.lockf(lock, fcntl.LOCK_EX)
            log = out/'log.jsonl'
            log.write_text(json.dumps(dict(event="start", step=0, budget_seconds=300,
                                           args=dict(batch_tokens=100, mix="dclm=1")))+"\n")
            warm, = self.board()['runs']
            self.assertEqual(warm['sources'], [])
            for i in [0, 10]:
                with log.open('a') as f:
                    print(json.dumps(dict(step=i, tok_s=5, loss=3, elapsed=1)), file=f)
                active, = self.board()['runs']
                self.assertEqual(active['schedule']['steps'], i+1)
                self.assertTrue(active['sources'])
                self.assertEqual(active['step'], i+1)

    def test_history_shapes(self):
        rows=[]
        best=None
        for i in range(302):
            name=f'20260101T000000Z-{i:06x}'
            val=1.0 if i<3 else (1 - i*1e-11 if i%4 else 1.01)
            kept=series.improves(val,best)
            row=dict(run=name,status='keep' if kept else 'discard',parent=best['run'] if best else "",
                     val_bpb=val, checkpoint=f"runs/{name}/final" if kept else "", tokens=10,steps=1,
                     diag_state="complete",**{k:.5+i*1e-11 for k in series.COLUMNS})
            if i==10:
                row.update(diag_state='incomplete',**{k:"" for k in series.COLUMNS})
            if i==11:
                row=dict(run=name,status='failed')
            elif kept:
                best=row
            rows.append(row)
        for count in [0,1,2,11,12,302]:
            series.write_rows(self.root,rows[:count])
            state=series.snapshot(self.root)
            svg=progress.chart(state)
            self.assertEqual(svg,progress.chart(state))
            tree=ET.fromstring(svg)
            self.assertGreaterEqual(int(tree.get("width")), 2*int(tree.get("height")))
            labels = [t.text for t in tree.findall(".//{*}text")]
            self.assertEqual(labels.count("MMLU"), int(count > 0))
            self.assertNotIn("%", svg)
            self.assertEqual(labels.count("CORE"), int(count > 0))
            for i, (key, *_) in enumerate(progress.PANELS):
                panel=tree.find(f".//{{*}}g[@id='metric-{i}']")
                dots=panel.findall('{*}circle')
                self.assertEqual(len(dots), count-int(count>11)-int(i>0 and count>10))
                expected = [r for r in state["rows"] if key in r["bench"]]
                if not count:
                    continue
                # Every measurement lives on axes, even with just one experiment.
                axes = [line for line in panel.findall("{*}line") if line.get("stroke") == progress.AXIS]
                horizontal = next(line for line in axes if line.get("y1") == line.get("y2"))
                vertical = next(line for line in axes if line.get("x1") == line.get("x2")
                                and line.get("y2") == horizontal.get("y1"))
                left, right = (float(horizontal.get(k)) for k in ("x1", "x2"))
                top, bottom = (float(vertical.get(k)) for k in ("y1", "y2"))
                self.assertGreater(right - left, int(tree.get("width")) * (.80 if i == 0 else .16))
                self.assertGreater(bottom - top, 45)
                for dot, row in zip(dots, expected, strict=True):
                    self.assertEqual(float(dot.get("data-value")), row["bench"][key])
                    self.assertEqual(dot.get("fill"), (progress.BLUE if i else progress.GREEN) if row["status"]=="keep" else progress.OTHER)
                    self.assertEqual(int(dot.get("data-experiment")), row["experiment"])
                    position = (row["experiment"] - 1) / (count - 1) if count > 1 else .5
                    self.assertAlmostEqual(float(dot.get("cx")), left + position * (right - left), delta=.001)
                    self.assertTrue(top < float(dot.get("cy")) < bottom)
                if count == 1:
                    self.assertFalse(panel.findall("{*}path"))
                    self.assertIn("1", [t.text for t in panel.findall("{*}text")])
                if i:
                    adjacent = sum(b["experiment"] == a["experiment"] + 1
                                   for a, b in zip(expected, expected[1:]))
                    self.assertEqual(len(panel.findall("{*}path")), adjacent)
            self.assertEqual('id="record"' in svg, sum(r["status"]=="keep" for r in state["rows"]) > 1)
            self.assertNotIn('NaN',svg)
            if count==2:
                self.assertEqual(state['rows'][1]['status'],'discard')

    def test_record_changes_only_on_a_new_champion(self):
        rows = []
        for i, (value, status) in enumerate([(1.0, 'keep'), (1.0, 'discard'), (1.2, 'discard'),
                                             (.9, 'keep'), (1.1, 'discard')], 1):
            name = f"20260101T000000Z-{i:06x}"
            rows.append(dict(run=name, status=status, val_bpb=value, diag_state="complete", geometry=f"shape {i}",
                             checkpoint=f"runs/{name}/final" if status == "keep" else "",
                             **{k: -.1+i*.025 for k in series.COLUMNS}))
        series.write_rows(self.root, rows)
        tree = ET.fromstring(progress.chart(series.snapshot(self.root)))
        primary = tree.find(".//{*}g[@id='metric-0']")
        dots = primary.findall("{*}circle")
        path = primary.find("{*}path[@id='record']").get("d")
        self.assertEqual(path, f'M{dots[0].get("cx")} {dots[0].get("cy")}'
                               f'L{dots[3].get("cx")} {dots[3].get("cy")}')
        self.assertLess(float(dots[0].get("cy")), float(dots[3].get("cy")))
        self.assertIn("Champion #4", "".join(primary.itertext()))
        self.assertIn("Latest #5", "".join(primary.itertext()))
        labels = " ".join(t.text for t in primary.findall("{*}text"))
        self.assertIn("Baseline #1   ·   shape 1", labels)
        self.assertIn("Champion #4   ·   shape 4", labels)
        self.assertNotIn("shape 5", labels)
        for role, dot in (("baseline", dots[0]), ("champion", dots[3])):
            marker = primary.find(f'{{*}}ellipse[@data-role="{role}"]')
            for key in ("cx", "cy"):
                self.assertEqual(marker.get(key), dot.get(key))
