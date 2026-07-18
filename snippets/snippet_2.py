import os, fcntl

fd = os.open(shard_path, os.O_RDONLY)
fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)   # <-- la línea que cambia todo
# ...
buf = os.pread(fd, n_bytes, offset)     # lectura explícita, sin mmap