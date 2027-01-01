import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from green50_blind import evaluate
from green50_2d import Gauge2D, view_id, RIMS, rim_height, rim_profile


class BlindSurvey(unittest.TestCase):
    def test_continuous_alignment_and_stability(self):
        g=Gauge2D()
        for k,signature in RIMS.items():
            np.testing.assert_allclose(g.transform(signature[0]),g.transforms[k])
        np.testing.assert_allclose(g.transform(428.),(g.transforms['A']+g.transforms['B'])/2)
        for height in (405.,448.,float('nan')):
            self.assertIsNone(g.locate(301,265,height))
        p=dict(pixel_status="MATCH",L_u=269,C_u=285,R_u=301,bottom_y=265)
        for h in (428.,427.5,428.,428.5,429.,428.,427.):
            text=g.read(p,h,'R')
        self.assertIn('V 428.0 R',text)
        self.assertEqual(g.result['rim_y'],428.)
        self.assertIn('moving',g.read(p,432.,'R'))
        self.assertIsNone(g.result)
        g.read(p,None,'R')
        self.assertEqual(g.read(p,428.,'R'),'1/7')
        self.assertIsNone(g.result)

    def test_intermediate_profile_replay(self):
        image=np.full((480,640,3),180,np.uint8)
        cv2.polylines(image,[np.array([[215,460],[283,438],[364,460]])],False,(10,10,10),20)
        profile=rim_profile(image)
        h=rim_height(profile)
        self.assertTrue(426<h<430)
        self.assertIsNone(view_id(image))  # gap between legacy A and B
        for bad in (None,[],[420]*150,[0]*20+profile[20:],profile[:63]+[0]*10+profile[73:],
                    [i+30 for i in profile],profile[:50]+[410]*45+profile[95:]):
            self.assertIsNone(rim_height(bad))
        frame=dict(pixels=dict(pixel_status="MATCH",L_u=269,C_u=285,R_u=301,bottom_y=265),
                   boxes=[dict(kind="green",confidence=.95)],view="AUTO",rim_profile=profile,
                   rim_y=440,reference="R")
        doc=dict(size=[640,480],sample=dict(h1=120,h2=50),frames=[frame]*7)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            truth=root/"truth.csv"
            truth.write_text("id,right_cm,forward_cm\nG001,0,40\n",encoding="utf8")
            path=root/"G001.json"
            path.write_text(json.dumps(doc),encoding="utf8")
            result=evaluate(root,truth)[0]
            self.assertEqual((result['view'],result['rim_y'],result['edge']),('AUTO',h,'R'))
            doc['frames'][3]=dict(frame,rim_profile=None)
            path.write_text(json.dumps(doc),encoding="utf8")
            self.assertNotIn("right_cm",evaluate(root,truth,True)[0])

    def test_replay_and_reject_multiple(self):
        pixels = dict(pixel_status="MATCH", L_u=351, C_u=374, R_u=398, bottom_y=286)
        frame = dict(pixels=pixels, view="B", boxes=[dict(kind="green", confidence=.9)])
        doc = dict(size=[640,480], sample=dict(h1=120,h2=50), frames=[frame]*7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            truth = root/"truth.csv"
            truth.write_text("id,right_cm,forward_cm\nG001,5,40\n", encoding="utf8")
            path = root/"survey.zip"
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("G001.json",json.dumps(doc))
            row = evaluate(path,truth)[0]
            self.assertEqual(row["status"],"OK")
            self.assertAlmostEqual(row["right_cm"],4.982239,places=5)
            doc["frames"][-1] = dict(frame, boxes=frame["boxes"]*2)
            (root/"G001.json").write_text(json.dumps(doc),encoding="utf8")
            self.assertNotEqual(evaluate(root,truth)[0]["status"],"OK")
            truth.write_text("id,right_cm,forward_cm\nG002,5,40\n",encoding="utf8")
            with self.assertRaises(ValueError):
                evaluate(root,truth)

    def test_d_legacy_is_diagnostic_only_and_reference_is_explicit(self):
        image = np.full((480,640,3), 180, np.uint8)
        cv2.polylines(image,[np.array([[215,438],[283,416],[364,438]])],False,(10,10,10),20)
        self.assertEqual(view_id(image),"D")
        p = dict(pixel_status="MATCH", L_u=269, C_u=285, R_u=301, bottom_y=234)
        frame = dict(pixels=p, view=None, boxes=[dict(kind="green",confidence=.93)])
        doc = dict(size=[640,480], sample=dict(h1=120,h2=50), frames=[frame]*7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            truth = root/"truth.csv"
            truth.write_text("id,right_cm,forward_cm,reference\nG001,0,40,R\n",encoding="utf8")
            (root/"G001.json").write_text(json.dumps(doc),encoding="utf8")
            (root/"G001.png").write_bytes(cv2.imencode(".png",image)[1].tobytes())
            self.assertNotIn("right_cm",evaluate(root,truth)[0])
            row = evaluate(root,truth,True)[0]
            self.assertEqual((row["status"],row["edge"],row["edge_u"]),("PNG_DIAGNOSTIC","R",301))
            self.assertAlmostEqual(row["right_cm"],-.548,places=3)
            self.assertAlmostEqual(row["forward_cm"],40.464,places=3)
            frame.update(view="D",reference="C")
            (root/"G001.json").write_text(json.dumps(doc),encoding="utf8")
            row = evaluate(root,truth,True)[0]
            self.assertEqual((row["status"],row["edge"]),("OK","R"))
            doc["frames"][2] = dict(frame,view=None)
            (root/"G001.json").write_text(json.dumps(doc),encoding="utf8")
            self.assertNotIn("right_cm",evaluate(root,truth,True)[0])
            truth.write_text("id,right_cm,forward_cm,reference\nG001,0,40,X\n",encoding="utf8")
            with self.assertRaises(ValueError):
                evaluate(root,truth)

    def test_d_rejects_occlusion_and_unstable_edges(self):
        image = np.full((480,640,3), 180, np.uint8)
        image[406:440,215:365]=0
        self.assertIsNone(view_id(image))
        gauge=Gauge2D()
        p=dict(pixel_status="MATCH",L_u=269,C_u=285,R_u=301,bottom_y=234)
        for _ in range(7):
            gauge.read(p,"D","C")
        self.assertEqual(gauge.result["edge_u"],285)
        self.assertEqual(gauge.read(dict(p,R_u=310),"D","R"),"Hold still")
        self.assertIsNone(gauge.result)
        self.assertIsNone(gauge.locate(0,0,"D"))


if __name__ == "__main__":
    unittest.main()
