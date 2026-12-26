"""Isolated ledger-only checkout, real backend adapter and deterministic SVG tests."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

import progress
import series
from delete_run import delete_run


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
            for i in range(7):
                panel=tree.find(f".//{{*}}g[@id='metric-{i}']")
                dots=panel.findall('{*}circle')
                self.assertEqual(len(dots), count-int(count>11)-int(i>0 and count>10))
                key = progress.PANELS[i][0]
                expected = [r for r in state["rows"] if key in r["bench"]]
                for dot, row in zip(dots, expected):
                    self.assertEqual(float(dot.get("data-value")), row["bench"][key])
                    self.assertEqual(dot.get("fill"), progress.GREEN if row["status"]=="keep" else progress.OTHER)
                    self.assertTrue(27 <= float(dot.get("cx")) <= (207 if i else 429))
                    if len(dots)>1:
                        self.assertTrue(146 <= float(dot.get("cy")) <= 178)
                    else:
                        self.assertEqual(float(dot.get("cy")), 72 if i else 87)
                if count <= 1:
                    self.assertFalse(panel.findall("{*}path"))
            self.assertEqual('id="record"' in svg,count>1)
            self.assertNotIn('NaN',svg)
            if count==2:
                self.assertEqual(state['rows'][1]['status'],'discard')
