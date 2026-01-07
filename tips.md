1. KIỂM TRA GPU & DRIVER TRÊN MÁY HOST (WINDOWS)  
Mở Command Prompt (CMD) hoặc PowerShell (không phải Docker):  
``nvidia-smi``  
image_1.png


2. Kiểm tra GPU và Driver trên Docker   
PS C:\Windows\system32> wsl --status Default Distribution: docker-desktop Default Version: 2 
PS C:\Windows\system32> wsl docker-desktop:/tmp/docker-desktop-root/mnt/host/c/Windows/system32# nvidia-smi -sh: nvidia-smi: not found  

3. Trên docker, chạy cmd để download driver  
``PS C:\Windows\system32> docker run --rm --gpus all nvidia/cuda:12.1.0-base nvidia-smi Unable to find image 'nvidia/cuda:12.1.0-base' locally docker: Error response from daemon: failed to resolve reference "docker.io/nvidia/cuda:12.1.0-base": docker.io/nvidia/cuda:12.1.0-base: not found``

4. Chạy tiếp command sau trên PowerShell administrator  
``docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi``
image_2.png

5. Run project  
``docker compose -f docker-compose.step6.yml build``  
``docker compose -f docker-compose.step6.yml up``

6. Kiểm tra dung lượng docker  
``docker system df``


7. Dọn dẹp cơ bản nhất (khuyến nghị chạy trước tiên)  
``docker system prune -a --volumes -f``

8. Nếu vẫn còn nhiều build cache  
``docker builder prune -a -f``

9. Quan trọng: Giải phóng thực sự dung lượng trên ổ C, powerasheel administrator  
``wsl --shutdown``  
``diskpart``  
````
select vdisk file="C:\Users\nguye\AppData\Local\Docker\wsl\disk\docker_data.vhdx"
attach vdisk readonly
compact vdisk
detach vdisk
exit
````
