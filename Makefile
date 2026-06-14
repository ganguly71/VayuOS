CC=arm-linux-gnueabihf-gcc
CFLAGS=-O2 -static

all:
	$(CC) $(CFLAGS) \
	kernel/*.c modules/*.c src/main.c \
	-Iinclude -o rootfs/vayuos
