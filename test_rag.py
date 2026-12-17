import unittest
from rag import fuse,validate,extract,ABSTAIN

class Tests(unittest.TestCase):
    def test_fusion(self): self.assertEqual(fuse([[0,1],[2,1]])[0],1)
    def test_valid(self): self.assertEqual(validate('Fact [1]',[{'id':1}])[1],[{'id':1}])
    def test_invalid(self): self.assertEqual(validate('Fact [9]',[{'id':1}])[1],[])
    def test_abstain(self): self.assertEqual(validate(ABSTAIN,[]),(ABSTAIN,[]))
    def test_text(self): self.assertEqual(extract('a.txt',b'hello'),[('Text','hello')])
    
if __name__=='__main__': unittest.main()
