"use strict";

// Prepared with vectorc from mortgage.vcir. Inputs use cents, basis points and months.
const mortgage = {loan:{hex:"0061736d0100000001090160047e7e7e7f017e030201000504010101010710020372756e0000066d656d6f727902000a58015602017f017e0340200020017e42e0d4037c42c0a907802105200020057c2100200020027d420020002002561b21002004200037030020042005370308200441106a2104200341016b2103200341004a0d000b20000f0b"}};

function compareLoans(mod, principal, rate, months, extra) {
  if (![principal,rate,months,extra].every(Number.isSafeInteger) ||
      principal<1000000 || principal>200000000 || rate<0 || rate>1500 ||
      months<12 || months>360 || extra<0 || extra>500000)
    throw new RangeError("Outside the demonstration range");
  const end = payment => Number(mod.run(BigInt(principal),BigInt(rate),BigInt(payment),months));
  // A payment below first-month interest can only grow the balance.
  let low=Math.floor(principal*rate/120000), high=principal+low+1;
  while (low<high) {
    const mid=Math.floor((low+high)/2);
    if (end(mid)===0) high=mid;
    else low=mid+1;
  }
  const shortfall=end(low-1);
  if (shortfall<=0) throw new Error("Payment boundary failed");
  function schedule(payment) {
    if (end(payment)!==0) throw new Error("Unpaid balance");
    const rows=new BigInt64Array(mod.memory.buffer,0,months*2);
    const balances=[principal];
    let interest=0;
    for(let i=0;i<months;i++) {
      const fee=Number(rows[2*i+1]), balance=Number(rows[2*i]);
      const previous=balances[i];
      if (fee!==Math.round(previous*rate/120000) || balance!==Math.max(0,previous+fee-payment))
        throw new Error("Monthly check failed");
      interest+=fee;
      balances.push(balance);
      if (!balance) break;
    }
    return {balances,interest,months:balances.length-1};
  }
  return {payment:low,shortfall,base:schedule(low),faster:schedule(low+extra)};
}

function startMortgage() {
  const mod=load("loan",mortgage);
  const money=new Intl.NumberFormat("en-US",{style:"currency",currency:"USD"});
  const dollars=c=>money.format(c/100);
  $("loanFile").href=mod.url;
  $("loanFile").textContent=mod.size+" bytes · Save Wasm ↓";
  function draw() {
    const principal=+$("borrow").value*100, rate=+$("apr").value, extra=+$("extra").value*100;
    const months=+$("years").value*12;
    const {base,faster,payment,shortfall}=compareLoans(mod,principal,rate,months,extra);
    $("borrowed").textContent=dollars(principal);
    $("annual").textContent=(rate/100).toFixed(2)+"%";
    $("duration").textContent=months/12+" years";
    $("added").textContent=dollars(extra);
    for (const input of $("loanInputs").querySelectorAll("input"))
      input.setAttribute("aria-valuetext",input.previousElementSibling.textContent);
    $("usual").textContent=dollars(payment)+" / month";
    $("boosted").textContent=dollars(payment+extra)+" / month";
    $("saved").textContent=dollars(base.interest-faster.interest)+" less interest";
    const earlier=base.months-faster.months;
    $("earlier").textContent=earlier===0?"Same payoff month":earlier+" month"+(earlier===1?"":"s")+" sooner";
    $("penny").textContent="Pay "+dollars(payment-1)+" each month and "+dollars(shortfall)+" remains after "+months+" months.";
    $("checked").textContent=(base.months+faster.months)+" monthly balances and interest charges checked against a separate calculation.";
    for (const [id,plan] of [["standard",base],["accelerated",faster]]) {
      $(id).setAttribute("points",plan.balances.map((b,i)=>(5+i*490/months)+","+(154-b*148/principal)).join(" "));
      $(id+"Total").textContent=dollars(plan.interest)+" interest · "+plan.months+" months";
    }
  }
  draw();
  $("loanInputs").oninput=draw;
  $("loanReset").onclick=()=>{
    for (const input of $("loanInputs").querySelectorAll("input")) input.value=input.defaultValue;
    draw();
  };
  $("loanPanel").hidden=false;
}

if (typeof module!=="undefined") module.exports={mortgage,compareLoans};
if (typeof document!=="undefined") {
  try { startMortgage(); }
  catch { $("loanError").textContent="The mortgage example could not start. Check WebAssembly support."; }
}
