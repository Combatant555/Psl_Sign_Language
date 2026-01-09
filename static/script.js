navigator.mediaDevices.getUserMedia({video:true})
.then(s=>document.getElementById("video").srcObject=s);