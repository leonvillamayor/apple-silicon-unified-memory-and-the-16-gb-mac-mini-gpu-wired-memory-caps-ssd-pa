def read_expert_slice(fd, offset, nbytes):
    # Límite explícito: el caller es responsable de liberar la referencia MLX
    # después de cada token. Sin F_NOCACHE, esta misma llamada inflaría RSS.
    return os.pread(fd, nbytes, offset)