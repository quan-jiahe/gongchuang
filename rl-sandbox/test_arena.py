import unittest
from arena import Arena, Box, expert

class Scoring(unittest.TestCase):
    def setUp(self):
        self.a=Arena("full",team="red",opponent=False)
        self.a.reset(9);self.a.blocks.clear();self.a.rough.clear()
        self.a.pos=(3,6);self.a.heading=2
    def state(self,kinds,x=2,y=6):
        self.a.boxes=[Box((x+i,y),k) for i,k in enumerate(kinds)]
    def push(self):
        return self.a.step(1)[-1]
    def test_first_ordinary(self):
        self.state(["ordinary"]);self.assertEqual(self.push()["score"],5)
        self.assertTrue(self.a.first)
    def test_core_not_first(self):
        self.state(["core"]);self.assertEqual(self.push()["reason"],"invalid_first_delivery")
        self.assertEqual(self.a.score,0)
    def test_first_wrong_slot(self):
        self.a.pos=(3,13);self.state(["ordinary"],y=13)
        self.assertEqual(self.push()["reason"],"invalid_first_delivery")
    def test_casualty(self):
        self.a.first=True;self.a.pos=(3,13);self.state(["casualty"],y=13)
        self.assertEqual(self.push()["score"],15)
    def test_wrong_slot(self):
        self.a.first=True;self.state(["casualty"])
        self.assertEqual(self.push()["score"],-10)
        self.assertEqual(len(self.a.boxes),1)
        self.assertFalse(self.a.zone(self.a.boxes[0].pos))
    def test_danger_at_safe_zone(self):
        self.state(["danger"]);self.assertEqual(self.push()["reason"],"danger_delivered_or_out")
    def test_danger_out(self):
        self.a.pos=(1,2);self.state(["danger"],x=0,y=2)
        self.assertEqual(self.push()["reason"],"danger_delivered_or_out")
    def test_ordinary_out(self):
        self.a.pos=(1,2);self.a.first=True;self.state(["ordinary"],x=0,y=2)
        self.assertEqual(self.push()["score"],-5);self.assertEqual(len(self.a.boxes),1)
    def test_four_in_chain(self):
        self.a.first=True;self.a.pos=(6,6)
        self.state(["ordinary"]*4)
        self.assertEqual(self.push()["reason"],"invalid_load")
    def test_casualty_mixed(self):
        self.a.first=True;self.a.pos=(4,6);self.state(["casualty","ordinary"])
        self.assertEqual(self.push()["reason"],"invalid_load")
    def test_opponent_zone(self):
        self.a.pos=(17,6);self.a.heading=0;self.a.boxes=[]
        state=self.push()
        self.assertEqual(state["score"],-5);self.assertEqual(state["reason"],"entered_opponent_zone")
    def test_opponent_gift(self):
        self.a.pos=(16,6);self.a.heading=0;self.state(["core"],x=17)
        state=self.push();self.assertEqual(state["other_score"],10);self.assertEqual(state["score"],0)
    def test_timeout_75_ticks(self):
        self.a.start_left=True;self.a.boxes=[Box((8,8),"ordinary")]
        for i in range(74): self.assertFalse(self.a.step(0)[2])
        self.assertEqual(self.a.step(0)[-1]["reason"],"stopped_15s")
    def test_separation_preserves_score(self):
        self.a.rival=(2,6);self.a.touch=50;self.a.score=5;self.a.start_left=True
        i=self.push();self.assertIn("referee_separation",i["events"]);self.assertEqual(i["score"],5)
    def test_reverse_does_not_push(self):
        self.a.pos=(1,2);self.a.heading=0;self.state(["ordinary"],x=0,y=2)
        self.a.step(4)
        self.assertEqual(self.a.pos,(1,2));self.assertEqual(self.a.boxes[0].pos,(0,2))
    def test_seed_structure(self):
        self.a.reset(19);s=self.a.snapshot()
        self.a.reset(19);self.assertEqual(self.a.snapshot(),s)
        self.assertEqual(len(s["boxes"]),20)
    def test_benchmark_first_stage(self):
        for seed in range(8):
            a=Arena("first",opponent=False);a.reset(seed)
            for _ in range(150):
                _,_,end,info=a.step(expert(a))
                if end:break
            self.assertEqual(info["score"],5)

if __name__=="__main__": unittest.main()

