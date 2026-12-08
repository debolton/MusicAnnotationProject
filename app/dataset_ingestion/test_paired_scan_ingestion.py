import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

import paired_scan_ingestion as mod


class PairedScanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        mod.ROOT = Path(self.tmp.name)
        self.app = FastAPI()
        self.app.include_router(mod.router)
        self.client = TestClient(self.app)
        rng = np.random.default_rng(9)
        im = np.full((600, 500), 246, np.uint8)
        for y in range(80, 500, 85):
            for j in range(5):
                cv2.line(im, (40, y+j*7), (460, y+j*7), 30, 1)
            for x in range(50, 460, 30):
                cv2.ellipse(im, (x, y+14), (5, 3), -15, 0, 360, 30, -1)
                cv2.line(im, (x+5, y+14), (x+5, y-4), 30, 1)
        for _ in range(120):
            x, y = rng.integers(30, 470), rng.integers(40, 550)
            cv2.circle(im, (int(x), int(y)), 2, int(rng.integers(20, 120)), -1)
        returned = im.copy()
        cv2.line(returned, (120, 100), (170, 175), 65, 4)
        self.clean = mod.png(im)
        self.returned = mod.png(returned)
        self.mask = np.zeros_like(im)
        cv2.line(self.mask, (120, 100), (170, 175), 255, 6)

    def tearDown(self):
        self.tmp.cleanup()

    def create(self, name='Page01'):
        return self.client.post('/api/paired-scan-ingestion/batches', data={'name': 'New parts', 'source_group': 'Score A'},
                                files=[('clean', (name+'.png', self.clean, 'image/png')),
                                       ('returned', (name+'.png', self.returned, 'image/png'))])

    def test_unmatched_rejected(self):
        r = self.client.post('/api/paired-scan-ingestion/batches', data={'name':'A','source_group':'G'},
            files=[('clean', ('Page01.png', self.clean, 'image/png')),
                   ('returned', ('Page02.png', self.returned, 'image/png'))])
        self.assertEqual(r.status_code, 422)

    def test_full_flow_and_guards(self):
        created = self.create()
        self.assertEqual(created.status_code, 200, created.text)
        batch = created.json()['batch_id']; prefix = '/api/paired-scan-ingestion/batches/'+batch
        self.assertEqual(self.client.post(prefix+'/prepare', json={'expected_pages':['Page01']}).status_code,409)
        aligned = self.client.post(prefix+'/align')
        self.assertEqual(aligned.status_code, 200, aligned.text)
        page = aligned.json()['pages'][0]
        self.assertEqual(page['registration']['automatic_gate'],'PASS', page)
        self.assertEqual(self.client.post(prefix+'/pages/Page01/review',json={'approved':True,'notes':'Verified alignment'}).status_code,409)
        uploaded = self.client.put(prefix+'/pages/Page01/mask', files={'mask': ('mask.png', mod.png(self.mask), 'image/png')})
        self.assertEqual(uploaded.status_code,200,uploaded.text)
        approved = self.client.post(prefix+'/pages/Page01/review',json={'approved':True,'notes':'Reviewed manually against clean print'})
        self.assertEqual(approved.status_code,200,approved.text)
        self.assertEqual(self.client.get(prefix).json()['pages'][0]['status'],'REVIEWED')
        prepared = self.client.post(prefix+'/prepare',json={'expected_pages':['Page01']})
        self.assertEqual(prepared.status_code,200,prepared.text)
        lock = prepared.json()['lock_id']
        self.assertEqual(self.client.put(prefix+'/pages/Page01/mask',files={'mask': ('mask.png', mod.png(self.mask), 'image/png')}).status_code,409)
        self.assertEqual(self.client.post(prefix+'/publish',json={'lock_id':'wrong'}).status_code,409)
        published = self.client.post(prefix+'/publish',json={'lock_id':lock})
        self.assertEqual(published.status_code,200,published.text)
        self.assertTrue((mod.ROOT/'evidence'/lock/'COMMIT.json').exists())
        self.assertEqual(self.client.post(prefix+'/publish',json={'lock_id':lock}).status_code,409)


if __name__ == '__main__':
    unittest.main()
