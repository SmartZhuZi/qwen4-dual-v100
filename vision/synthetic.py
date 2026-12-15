import math,struct,zlib,random
def block(t,b):
    return struct.pack('>I',len(b))+t+b+struct.pack('>I',zlib.crc32(t+b))
def generate(n,w,h,seed):
    r=random.Random(seed)
    raw=b''.join(b'\0'+r.randbytes(w*3) for _ in range(h))
    data=b'\x89PNG\r\n\x1a\n'+block(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+block(b'IDAT',zlib.compress(raw,1))+block(b'IEND',b'')
    with open(n+'.png','wb') as f:f.write(data)
for i,n in enumerate([110,544,544,644,714,714,728,899,984,984,984]):
    x=max(x for x in range(1,math.isqrt(n)+1) if n%x==0)
    generate('s%02d'%i,x*32,n//x*32,492+i)
