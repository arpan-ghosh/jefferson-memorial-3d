import sys
from PIL import Image
fs=sys.argv[2:]; ims=[Image.open(f).convert('RGB') for f in fs]; w=1000; h=int(w*ims[0].height/ims[0].width); S=Image.new('RGB',(w*2,h*((len(ims)+1)//2)))
for i,m in enumerate(ims): S.paste(m.resize((w,h)),(i%2*w,i//2*h))
S.save(sys.argv[1],quality=88)
