set pagination off
break forward
run model.bin samples/images.idx samples/labels.idx show 2
print n
print w->x.shape
finish
print w->y.data[0]@10
continue
